/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ultrasound_simulator/core/raytracing_ultrasound_simulator.hpp"

#include <spdlog/fmt/fmt.h>
#include <algorithm>
#include <filesystem>
#include <iterator>

#include "ultrasound_simulator/core/probe.hpp"
#include "ultrasound_simulator/core/radial_geometry.hpp"
#include "ultrasound_simulator/core/world.hpp"
#include "ultrasound_simulator/core/write_image.hpp"
#include "ultrasound_simulator/cuda/cuda_algorithms.hpp"
#include "ultrasound_simulator/cuda/optix_trace.hpp"

namespace ultrasound_simulator {

template <typename T>
struct SbtRecord {
  __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
  T data;
};

typedef SbtRecord<RayGenData> RayGenSbtRecord;
typedef SbtRecord<MissData> MissSbtRecord;
typedef SbtRecord<HitGroupData> HitGroupSbtRecord;

/// One-tap PSF for an axis without a fixed spatial sample pitch.
static std::unique_ptr<CudaMemory> create_impulse_psf(cudaStream_t stream) {
  const float impulse = 1.0f;
  auto buffer = std::make_unique<CudaMemory>(sizeof(float), stream);
  buffer->upload(&impulse, stream);
  return buffer;
}

/// Distance between two samples of a scanline [mm], see get_intensity_offset()
static float get_sample_spacing(const RaytracingUltrasoundSimulator::SimParams& sim_params) {
  return sim_params.t_far / static_cast<float>(sim_params.buffer_size - 1);
}

/**
 * @brief Create Gaussian PSF kernel, optionally modulated by cosine.
 *
 * @param stream CUDA stream
 * @param width Standard deviation of Gaussian representation of point spread function [mm]
 * @param dx Distance between two samples of the convolved axis [mm]. A one-tap kernel is returned
 *           if there is no such distance (not positive or not finite).
 * @param freq Optional spatial frequency for cosine modulation [1/mm]
 *
 * @returns 1D PSF kernel array
 */
static std::unique_ptr<CudaMemory> create_gaussian_psf(cudaStream_t stream, float width, float dx,
                                                       float freq = 0.f) {
  if (!std::isfinite(dx) || (dx <= 0.f)) { return create_impulse_psf(stream); }

  const uint32_t size =
      uint32_t(std::ceil(width / dx)) * 10 + 1;  // convolution filter size is 10x sigma
  std::vector<float> gaussian(size);

  const float t = -1.f / (2.f * std::pow(width, 2.f));

  float amplitude_integral = 0.f;
  for (int index = 0; index < size; ++index) {
    const float x = float(index - float(size / 2)) * dx;
    const float value = std::exp((x * x) * t);
    amplitude_integral += value;
    gaussian[index] = value;
  }
  // Normalize
  if (amplitude_integral != 0.f) {
    amplitude_integral = 1.f / amplitude_integral;
    for (int index = 0; index < size; ++index) { gaussian[index] *= amplitude_integral; }
  }

  if (freq != 0.f) {
    for (int index = 0; index < size; ++index) {
      const float x = float(index - float(size / 2)) * dx;
      // Modulate Gaussian with cosine at given frequency
      gaussian[index] *= -std::cos(2.f * M_PI * freq * x);
    }
  }

  auto buffer = std::make_unique<CudaMemory>(size * sizeof(float), stream);
  buffer->upload(gaussian.data(), stream);
  return buffer;
}

struct ControlPoint {
  float depth;  // cm
  float amp;    // dB
};

/**
 * Create a piece-wise linear TGC curve from control points. The gain is constant before the first
 * and after the last control point.
 *
 * @param depth_samples Number of samples along depth
 * @param control_points Vector of (depth_cm, gain_db) pairs
 * @param sample_spacing Distance between two depth samples [mm]
 * @return TGC curve interpolated from control points
 */
static std::unique_ptr<CudaMemory> create_piece_wise_tgc(
    cudaStream_t stream, uint32_t depth_samples, const std::vector<ControlPoint>& control_points,
    float sample_spacing) {
  std::vector<float> tgc_curve(depth_samples);

  float first_value;
  for (uint32_t i = 0; i < depth_samples; ++i) {
    // Depth in cm
    const float depth = i * sample_spacing * 0.1f;

    // Interpolate between the control points before and after this depth
    const auto after = std::find_if(control_points.begin(),
                                    control_points.end(),
                                    [depth](const ControlPoint& p) { return depth <= p.depth; });
    float value;
    if (after == control_points.end()) {
      value = control_points.back().amp;
    } else if (after == control_points.begin()) {
      value = after->amp;
    } else {
      const auto before = std::prev(after);
      value = before->amp + (after->amp - before->amp) *
                                ((depth - before->depth) / (after->depth - before->depth));
    }

    // Convert from dB to linear scale
    value = std::pow(10.f, value / 20.f);

    // Normalize to start at 1
    if (i == 0) {
      first_value = value;
      value = 1.f;
    } else {
      value = value / first_value;
    }
    tgc_curve[i] = value;
  }

  auto d_tgc_curve = std::make_unique<CudaMemory>(depth_samples * sizeof(float), stream);
  d_tgc_curve->upload(tgc_curve.data(), stream);

  return std::move(d_tgc_curve);
}

RaytracingUltrasoundSimulator::RaytracingUltrasoundSimulator(World* world,
                                                             const Materials* materials)
    : world_(world), materials_(materials) {
  // Initialize OptiX
  context_ = optix_init();

  // Create the OptiX pipeline
  optix_create_pipeline(context_.get(),
                        pipeline_,
                        raygen_prog_group_,
                        miss_prog_group_,
                        hitgroup_prog_group_sphere_,
                        hitgroup_prog_group_triangles_);

  const cudaStream_t stream = cudaStreamPerThread;

  // Build the acceleration structure
  world_->build(context_.get(), stream);

  // Set up the shader binding table
  const size_t raygen_record_size = sizeof(RayGenSbtRecord);
  raygen_record_.resize(raygen_record_size);
  shader_binding_table_.raygenRecord = raygen_record_.get_device_ptr(stream);

  MissSbtRecord ms_sbt;
  OPTIX_CHECK(optixSbtRecordPackHeader(miss_prog_group_.get(), &ms_sbt));
  const size_t miss_record_size = sizeof(MissSbtRecord);
  miss_record_.resize(miss_record_size);
  miss_record_.upload(&ms_sbt, stream);
  shader_binding_table_.missRecordBase = miss_record_.get_device_ptr(stream);
  shader_binding_table_.missRecordStrideInBytes = sizeof(MissSbtRecord);
  shader_binding_table_.missRecordCount = 1;

  const std::vector<OptixBuildInput>& build_input = world_->get_build_input();
  const std::vector<HitGroupData>& hit_group_data = world_->get_hit_group_data();
  std::vector<HitGroupSbtRecord> hg_sbt(hit_group_data.size());
  for (size_t index = 0; index < hit_group_data.size(); ++index) {
    if (build_input[index].type == OptixBuildInputType::OPTIX_BUILD_INPUT_TYPE_SPHERES) {
      OPTIX_CHECK(optixSbtRecordPackHeader(hitgroup_prog_group_sphere_.get(), &hg_sbt[index]));
    } else if (build_input[index].type == OptixBuildInputType::OPTIX_BUILD_INPUT_TYPE_TRIANGLES) {
      OPTIX_CHECK(optixSbtRecordPackHeader(hitgroup_prog_group_triangles_.get(), &hg_sbt[index]));
    } else {
      throw std::runtime_error("Unhandled OptiX build input type");
    }
    hg_sbt[index].data = hit_group_data[index];
  }

  const size_t hitgroup_record_size = hg_sbt.size() * sizeof(HitGroupSbtRecord);
  hitgroup_record_.resize(hitgroup_record_size);
  hitgroup_record_.upload(&hg_sbt[0], stream);

  shader_binding_table_.hitgroupRecordBase = hitgroup_record_.get_device_ptr(stream);
  shader_binding_table_.hitgroupRecordStrideInBytes = sizeof(HitGroupSbtRecord);
  shader_binding_table_.hitgroupRecordCount = hit_group_data.size();

  pipeline_params_.resize(sizeof(Params));

  cuda_algorithms_ = std::make_shared<CUDAAlgorithms>();
}

void RaytracingUltrasoundSimulator::update_psfs(const BaseProbe* probe,
                                                const SimParams& sim_params) {
  const cudaStream_t stream = sim_params.stream;

  // The probe can be another one, or the same one changed by a setter, on every call. Drop a PSF
  // when any value that determines its coefficients changes.
  const float axial_resolution = probe->get_axial_resolution();
  const float wave_length = probe->get_wave_length();
  const float sample_spacing = get_sample_spacing(sim_params);
  if ((psf_ax_resolution_ != axial_resolution) || (psf_ax_wave_length_ != wave_length) ||
      (psf_ax_sample_spacing_ != sample_spacing)) {
    psf_ax_resolution_ = axial_resolution;
    psf_ax_wave_length_ = wave_length;
    psf_ax_sample_spacing_ = sample_spacing;
    psf_ax_.reset();
  }

  const float lateral_resolution = probe->get_lateral_resolution();
  const float element_spacing = probe->get_element_spacing();
  if ((psf_lat_resolution_ != lateral_resolution) ||
      (psf_lat_element_spacing_ != element_spacing)) {
    psf_lat_resolution_ = lateral_resolution;
    psf_lat_element_spacing_ = element_spacing;
    psf_lat_.reset();
  }

  // Distance between two elevational planes, see __raygen__rg(). Also checked for a probe with one
  // elevational sample, which does not use this PSF: the next probe with several samples must not
  // find one built for an older distance.
  const float plane_spacing =
      probe->get_elevational_height() / static_cast<float>(probe->get_num_el_samples());
  if (psf_elev_plane_spacing_ != plane_spacing) {
    psf_elev_plane_spacing_ = plane_spacing;
    psf_elev_.reset();
  }

  if (!psf_ax_) {
    psf_ax_ = create_gaussian_psf(stream, axial_resolution, sample_spacing, 1.f / wave_length);
  }

  if (!psf_lat_) { psf_lat_ = create_gaussian_psf(stream, lateral_resolution, element_spacing); }

  if ((probe->get_num_el_samples() > 1) && !psf_elev_) {
    psf_elev_ = create_gaussian_psf(stream, 2.f, plane_spacing);
  }
}

RaytracingUltrasoundSimulator::SimResult RaytracingUltrasoundSimulator::simulate(
    const BaseProbe* probe, const SimParams& sim_params) {
  CudaTiming cuda_timing(sim_params.enable_cuda_timing, "Simulation", sim_params.stream);

  // Update the ray gen record
  {
    RayGenSbtRecord rg_sbt{};

    rg_sbt.data.probe_type = static_cast<int>(probe->get_probe_type());

    rg_sbt.data.sector_angle = probe->get_sector_angle();
    rg_sbt.data.start_angle = probe->get_start_angle();
    rg_sbt.data.transducer_offset_radius = probe->get_transducer_offset_radius();
    rg_sbt.data.beam_tilt = probe->get_beam_tilt();
    rg_sbt.data.rotation_direction = static_cast<int>(probe->get_rotation_direction());
    rg_sbt.data.elevational_height =
        probe->get_num_el_samples() ? probe->get_elevational_height() : 0.f;
    rg_sbt.data.radius = probe->get_radius();

    rg_sbt.data.width = probe->get_width();
    rg_sbt.data.position = probe->get_pose().position_;
    rg_sbt.data.rotation_matrix = probe->get_pose().rotation_matrix_;

    OPTIX_CHECK(optixSbtRecordPackHeader(raygen_prog_group_.get(), &rg_sbt));
    raygen_record_.upload(&rg_sbt, sim_params.stream);
  }

  auto d_scanlines =
      std::make_unique<CudaMemory>(sim_params.buffer_size * probe->get_num_elements() *
                                       probe->get_num_el_samples() * sizeof(float),
                                   sim_params.stream);
  // Initialize scan lines to zero, the algorithm adds reflected and refracted rays in place
  CUDA_CHECK(cudaMemsetAsync(
      d_scanlines->get_ptr(sim_params.stream), 0, d_scanlines->get_size(), sim_params.stream));

  {
    CudaTiming cuda_timing(sim_params.enable_cuda_timing, "OptiX", sim_params.stream);

    //
    // launch
    //
    Params params{};
    params.scanlines = reinterpret_cast<float*>(d_scanlines->get_ptr(sim_params.stream));
    params.buffer_size = sim_params.buffer_size;
    params.t_far = sim_params.t_far;
    params.min_intensity = sim_params.min_intensity;
    params.max_depth = sim_params.max_depth;
    params.use_scattering = sim_params.use_scattering;
    params.materials =
        reinterpret_cast<Material*>(materials_->get_material_data()->get_ptr(sim_params.stream));
    params.background_material_id = materials_->get_index(world_->get_background_material());
    params.scattering_texture = world_->get_scattering_texture();
    params.handle = world_->get_gas_handle();
    params.source_frequency = probe->get_frequency();
    params.contact_epsilon = sim_params.contact_epsilon;

    pipeline_params_.upload(&params, sim_params.stream);

    OPTIX_CHECK(optixLaunch(pipeline_.get(),
                            sim_params.stream,
                            pipeline_params_.get_device_ptr(sim_params.stream),
                            pipeline_params_.get_size(),
                            &shader_binding_table_,
                            probe->get_num_elements(),
                            probe->get_num_el_samples(),
                            /*depth=*/1));
    CUDA_CHECK(cudaPeekAtLastError());
  }

  const uint2 plane_size = make_uint2(sim_params.buffer_size, probe->get_num_elements());
  const uint3 size = make_uint3(plane_size.x, plane_size.y, probe->get_num_el_samples());

  // Retain the pre-processing scanlines only when the metadata API requests them.
  std::unique_ptr<CudaMemory> raw_rf_data;
  if (sim_params.return_raw_rf) {
    raw_rf_data = std::make_unique<CudaMemory>(plane_size.x * plane_size.y * sizeof(float),
                                               sim_params.stream);
    if (size.z > 1) {
      cuda_algorithms_->mean_planes(d_scanlines.get(), size, raw_rf_data.get(), sim_params.stream);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(raw_rf_data->get_ptr(sim_params.stream),
                                 d_scanlines->get_ptr(sim_params.stream),
                                 raw_rf_data->get_size(),
                                 cudaMemcpyDeviceToDevice,
                                 sim_params.stream));
    }
  }

  if (sim_params.write_debug_images) {
    std::filesystem::create_directory("debug_images");
    for (uint32_t plane = 0; plane < size.z; ++plane) {
      write_image(d_scanlines.get(),
                  plane_size,
                  fmt::format("debug_images/0_scanlines{0:03}.png", plane),
                  nullptr /*min_max*/,
                  plane * plane_size.x * plane_size.y * sizeof(float));
    }
  }

  // Process "RF data" into B - mode image

  // 1. PSF Convolution
  if (sim_params.conv_psf) {
    {
      CudaTiming cuda_timing(sim_params.enable_cuda_timing, "PSF Convolution", sim_params.stream);

      update_psfs(probe, sim_params);

      psf_tmp_.resize(d_scanlines->get_size(), sim_params.stream);
      cuda_algorithms_->convolve_rows(
          d_scanlines.get(), size, &psf_tmp_, psf_ax_.get(), sim_params.stream);
      cuda_algorithms_->convolve_columns(
          &psf_tmp_, size, d_scanlines.get(), psf_lat_.get(), sim_params.stream);

      if (probe->get_num_el_samples() > 1) {
        cuda_algorithms_->convolve_planes(
            d_scanlines.get(), size, &psf_tmp_, psf_elev_.get(), sim_params.stream);

        auto d_plane = std::make_unique<CudaMemory>(
            sim_params.buffer_size * probe->get_num_elements() * sizeof(float), sim_params.stream);
        cuda_algorithms_->mean_planes(&psf_tmp_, size, d_plane.get(), sim_params.stream);

        d_scanlines = std::move(d_plane);
      }
    }

    if (sim_params.write_debug_images) {
      write_image(d_scanlines.get(), plane_size, "debug_images/1_psf.png");
    }
  } else if (probe->get_num_el_samples() > 1) {
    // Average the elevation planes before forming the image when PSF convolution is off.
    auto d_plane = std::make_unique<CudaMemory>(
        sim_params.buffer_size * probe->get_num_elements() * sizeof(float), sim_params.stream);
    cuda_algorithms_->mean_planes(d_scanlines.get(), size, d_plane.get(), sim_params.stream);
    d_scanlines = std::move(d_plane);
  }

  // 1.5 Time-Gain-Compensation
  {
    CudaTiming cuda_timing(
        sim_params.enable_cuda_timing, "Time-Gain-Compensation", sim_params.stream);

    const float sample_spacing = get_sample_spacing(sim_params);
    if (!tgc_curve_ || (tgc_curve_->get_size() / sizeof(float) != sim_params.buffer_size) ||
        (tgc_sample_spacing_ != sample_spacing)) {
      std::vector<ControlPoint> control_points{{0.f, 0.f}, {40.f, 28.f}};  // (depth [cm], amp [dB])

      tgc_curve_ = create_piece_wise_tgc(
          sim_params.stream, sim_params.buffer_size, control_points, sample_spacing);
      tgc_sample_spacing_ = sample_spacing;
    }
    cuda_algorithms_->mul_row(d_scanlines.get(), plane_size, tgc_curve_.get(), sim_params.stream);
  }
  if (sim_params.write_debug_images) {
    write_image(d_scanlines.get(), plane_size, "debug_images/2_tgc.png");
  }

  // 2. Envelope detection
  {
    CudaTiming cuda_timing(sim_params.enable_cuda_timing, "Envelope detection", sim_params.stream);

    cuda_algorithms_->hilbert_row(d_scanlines.get(), plane_size, sim_params.stream);
  }
  if (sim_params.write_debug_images) {
    write_image(d_scanlines.get(), plane_size, "debug_images/3_envelope_detection.png");
  }

  // 3. Log compression
  {
    CudaTiming cuda_timing(sim_params.enable_cuda_timing, "Log compression", sim_params.stream);

    cuda_algorithms_->log_compression(
        d_scanlines.get(), plane_size, 20.f, 1e-19f, sim_params.stream);
  }
  if (sim_params.write_debug_images) {
    write_image(d_scanlines.get(), plane_size, "debug_images/4_log_compression.png");
  }

  // 4. Median clip filter for speckle noise reduction
  // Speckle noise is a type of salt-and-pepper noise, where the noise is randomly distributed
  // across the image. The median filter is a good way to reduce speckle noise.
  // https://en.wikipedia.org/wiki/Salt-and-pepper_noise
  if (sim_params.median_clip_filter) {
    {
      CudaTiming cuda_timing(
          sim_params.enable_cuda_timing, "Median clip filter", sim_params.stream);

      // Create temporary buffer for filter output
      auto d_filtered = std::make_unique<CudaMemory>(d_scanlines->get_size(), sim_params.stream);

      // Apply median clip filter with 5x1 kernel, dMin=-60, dMax=0 (clamping)
      cuda_algorithms_->median_clip_filter(d_scanlines.get(),
                                           plane_size,
                                           d_filtered.get(),
                                           5,
                                           -60.0f,
                                           0.0f,
                                           sim_params.stream,
                                           probe->get_probe_type() == ProbeType::PROBE_TYPE_RADIAL);

      // Replace original with filtered data
      d_scanlines = std::move(d_filtered);
    }
    if (sim_params.write_debug_images) {
      write_image(d_scanlines.get(), plane_size, "debug_images/5_median_clip.png");
    }
  }

  // 5. Scan conversion - based on probe type
  std::unique_ptr<CudaMemory> b_mode;
  {
    CudaTiming cuda_timing(sim_params.enable_cuda_timing, "Scan conversion", sim_params.stream);

    switch (probe->get_probe_type()) {
      case ProbeType::PROBE_TYPE_PHASED_ARRAY:
        b_mode = cuda_algorithms_->scan_convert_phased(d_scanlines.get(),
                                                       plane_size,
                                                       probe->get_sector_angle(),
                                                       sim_params.t_far,
                                                       sim_params.b_mode_size,
                                                       sim_params.stream);
        break;
      case ProbeType::PROBE_TYPE_LINEAR_ARRAY:
        b_mode = cuda_algorithms_->scan_convert_linear(d_scanlines.get(),
                                                       plane_size,
                                                       probe->get_width(),
                                                       sim_params.t_far,
                                                       sim_params.b_mode_size,
                                                       sim_params.stream);
        break;
      case ProbeType::PROBE_TYPE_CURVILINEAR:

        b_mode = cuda_algorithms_->scan_convert_curvilinear(d_scanlines.get(),
                                                            plane_size,
                                                            probe->get_sector_angle(),
                                                            probe->get_radius(),
                                                            sim_params.t_far + probe->get_radius(),
                                                            sim_params.b_mode_size,
                                                            sim_params.stream);
        break;
      case ProbeType::PROBE_TYPE_RADIAL:
        b_mode = cuda_algorithms_->scan_convert_radial(d_scanlines.get(),
                                                       plane_size,
                                                       probe->get_start_angle(),
                                                       probe->get_dead_zone_radius(),
                                                       sim_params.t_far,
                                                       sim_params.b_mode_size,
                                                       sim_params.stream,
                                                       probe->get_rotation_direction());
        break;
      default:
        throw std::runtime_error("Unhandled ultrasound probe type during scan conversion");
    }
  }

  // extract min and max x and z values based on probe type
  float min_x = 0.f;
  float max_x = 0.f;
  float min_z = 0.f;
  float max_z = 0.f;

  switch (probe->get_probe_type()) {
    case ProbeType::PROBE_TYPE_PHASED_ARRAY: {
      float sector_angle_rad = probe->get_sector_angle() * M_PI / 180.0f;
      min_x = sim_params.t_far * std::sin(-sector_angle_rad / 2.0f);
      max_x = sim_params.t_far * std::sin(sector_angle_rad / 2.0f);
      min_z = 0.f;  // Phased array image typically starts at depth 0 from the origin
      max_z = sim_params.t_far * std::cos(sector_angle_rad / 2.0f);
    } break;
    case ProbeType::PROBE_TYPE_LINEAR_ARRAY:
      min_x = -probe->get_width() / 2.0f;
      max_x = probe->get_width() / 2.0f;
      min_z = 0.f;
      max_z = sim_params.t_far;
      break;
    case ProbeType::PROBE_TYPE_CURVILINEAR: {
      float sector_angle_in_rad = probe->get_sector_angle() * M_PI / 180.0f;  // Use generic getter
      float current_radius = probe->get_radius();                             // Use generic getter
      min_x = (current_radius + sim_params.t_far) * std::sin(-sector_angle_in_rad / 2.0f);
      max_x = (current_radius + sim_params.t_far) * std::sin(sector_angle_in_rad / 2.0f);
      float z_behind_image_origin = current_radius * (1 - std::cos(sector_angle_in_rad / 2.0f));
      min_z = -sim_params.t_far;  // Curvilinear depth can be negative relative to image origin if
                                  // radius is large
      max_z = z_behind_image_origin;
    } break;
    case ProbeType::PROBE_TYPE_RADIAL: {
      // The converter fits the circular field of view to the shorter image side, so the longer
      // side extends past +-t_far; report the extent of the pixel grid it actually produces.
      const uint2 size = sim_params.b_mode_size;
      const float spacing = radial_pixel_spacing(sim_params.t_far, size.x, size.y);
      max_x = 0.5f * spacing * static_cast<float>(size.x - 1);
      min_x = -max_x;
      max_z = 0.5f * spacing * static_cast<float>(size.y - 1);
      min_z = -max_z;
    } break;
    default:
      throw std::runtime_error("Unhandled ultrasound probe type while computing image bounds");
  }

  // Update the class member variables
  min_x_ = min_x;
  max_x_ = max_x;
  min_z_ = min_z;
  max_z_ = max_z;

  SimResult result;
  result.raw_rf_data = std::move(raw_rf_data);
  result.rf_data = std::move(d_scanlines);
  result.b_mode = std::move(b_mode);
  result.scanline_timestamps = probe->get_scanline_timestamps();

  return result;
}

}  // namespace ultrasound_simulator
