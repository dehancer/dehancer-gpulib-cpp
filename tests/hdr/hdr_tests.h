//
// Out-of-range (HDR) value tests.
//
// The library must never clip values to 0..1:
//   - float32/float16 textures must store and return values < 0 and > 1;
//   - blend kernels must not clamp results nor opacity;
//   - stream kernel must not clamp the source color;
//   - LUT (1D/3D) samplers must clamp *coordinates* to the edge texel (no mirroring),
//     so out-of-range lookups return the LUT edge value.
//

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "dehancer/gpu/Lib.h"
#include "tests/test_config.h"

namespace hdr_test {

    using dehancer::CommandEncoder;
    using dehancer::Function;
    using dehancer::Texture;
    using dehancer::TextureDesc;
    using PixelFormat = TextureDesc::PixelFormat;
    using Type = TextureDesc::Type;

    constexpr size_t kSize = 4;      // 2D textures are kSize x kSize
    constexpr float  kEps  = 1e-5f;

    struct Rgba { float r, g, b, a; };

    /***
     * IEEE 754 binary16 -> float
     */
    inline float half_to_float(uint16_t h) {
      const uint32_t sign = (h >> 15) & 0x1;
      const uint32_t exp  = (h >> 10) & 0x1f;
      const uint32_t man  = h & 0x3ff;
      float value;
      if (exp == 0)       value = std::ldexp((float) man, -24);
      else if (exp == 31) value = man ? NAN : INFINITY;
      else                value = std::ldexp((float) (man | 0x400), (int) exp - 25);
      return sign ? -value : value;
    }

    inline std::vector<Rgba> read_texels(const Texture& texture) {
      const size_t count = texture->get_width() * texture->get_height() * texture->get_depth();
      std::vector<Rgba> result(count);

      if (texture->get_pixel_format() == PixelFormat::rgba32float) {
        std::vector<float> data(count * 4);
        auto error = texture->get_contents(data.data(), data.size() * sizeof(float));
        EXPECT_FALSE(error) << error.message();
        std::memcpy(result.data(), data.data(), data.size() * sizeof(float));
      }
      else if (texture->get_pixel_format() == PixelFormat::rgba16float) {
        std::vector<uint16_t> data(count * 4);
        auto error = texture->get_contents(data.data(), data.size() * sizeof(uint16_t));
        EXPECT_FALSE(error) << error.message();
        for (size_t i = 0; i < count; ++i) {
          result[i] = {half_to_float(data[i * 4 + 0]),
                       half_to_float(data[i * 4 + 1]),
                       half_to_float(data[i * 4 + 2]),
                       half_to_float(data[i * 4 + 3])};
        }
      }
      else {
        ADD_FAILURE() << "unsupported pixel format";
      }
      return result;
    }

    inline Texture make_texture_2d(const void* queue, PixelFormat format, size_t w = kSize, size_t h = kSize) {
      return TextureDesc{.width = w, .height = h, .pixel_format = format}.make(queue);
    }

    inline void expect_all(const std::vector<Rgba>& texels, const Rgba& expected, const std::string& what, float eps = kEps) {
      ASSERT_FALSE(texels.empty()) << what;
      for (size_t i = 0; i < texels.size(); ++i) {
        const auto& t = texels[i];
        EXPECT_NEAR(t.r, expected.r, eps) << what << " texel " << i << " (r)";
        EXPECT_NEAR(t.g, expected.g, eps) << what << " texel " << i << " (g)";
        EXPECT_NEAR(t.b, expected.b, eps) << what << " texel " << i << " (b)";
        EXPECT_NEAR(t.a, expected.a, eps) << what << " texel " << i << " (a)";
      }
    }

    inline dehancer::math::float4 f4(const Rgba& c) {
      return dehancer::math::float4{c.r, c.g, c.b, c.a};
    }

    inline void fill(const void* queue, const Texture& texture, const Rgba& value) {
      Function kernel(queue, "kernel_hdr_fill");
      auto v = f4(value);
      kernel.execute([&](CommandEncoder& encoder) {
          encoder.set(texture, 0);
          encoder.set(v, 1);
          return CommandEncoder::Size::From(texture);
      });
    }

    /***
     * Storage: textures keep values outside 0..1
     */
    inline int storage_float32_upload(int, const void* queue, const std::string&) {
      const std::vector<Rgba> source = {
              {-0.5f, 2.0f, 100.0f, 1.0f}, {-1000.0f, 0.0f, 1.0f, 65504.0f},
              {1.0001f, -0.0001f, 5.5f, 0.5f}, {-3.25f, 4.75f, 123456.0f, 2.0f}};

      auto texture = TextureDesc{.width = 2, .height = 2, .pixel_format = PixelFormat::rgba32float}
              .make(queue, reinterpret_cast<const float*>(source.data()));

      auto texels = read_texels(texture);
      EXPECT_EQ(texels.size(), source.size());
      for (size_t i = 0; i < std::min(texels.size(), source.size()); ++i) {
        EXPECT_FLOAT_EQ(texels[i].r, source[i].r) << "texel " << i;
        EXPECT_FLOAT_EQ(texels[i].g, source[i].g) << "texel " << i;
        EXPECT_FLOAT_EQ(texels[i].b, source[i].b) << "texel " << i;
        EXPECT_FLOAT_EQ(texels[i].a, source[i].a) << "texel " << i;
      }
      return 0;
    }

    inline int storage_float32_kernel(int, const void* queue, const std::string&) {
      auto texture = make_texture_2d(queue, PixelFormat::rgba32float);
      const Rgba value = {-0.5f, 2.0f, 1000.25f, 3.0f};
      fill(queue, texture, value);
      expect_all(read_texels(texture), value, "float32 fill");
      return 0;
    }

    inline int storage_float16_kernel(int, const void* queue, const std::string&) {
      auto texture = make_texture_2d(queue, PixelFormat::rgba16float);
      // exactly representable in binary16
      const Rgba value = {-0.5f, 2.0f, 4096.0f, 60000.0f};
      fill(queue, texture, value);
      expect_all(read_texels(texture), value, "float16 fill", 0.0f);
      return 0;
    }

    /***
     * Blend kernels do not clamp
     */
    inline std::vector<Rgba> run_blend(const void* queue,
                                       DHCR_BlendingMode mode,
                                       const Rgba& base,
                                       const Rgba& overlay,
                                       const Rgba& opacity) {
      auto destination = make_texture_2d(queue, PixelFormat::rgba32float);
      Function kernel(queue, "kernel_hdr_blend");
      auto b = f4(base), o = f4(overlay), p = f4(opacity);
      int m = (int) mode;
      kernel.execute([&](CommandEncoder& encoder) {
          encoder.set(destination, 0);
          encoder.set(b, 1);
          encoder.set(o, 2);
          encoder.set(p, 3);
          encoder.set(m, 4);
          return CommandEncoder::Size::From(destination);
      });
      return read_texels(destination);
    }

    inline int blend_add_above_one(int, const void* queue, const std::string&) {
      expect_all(run_blend(queue, DHCR_Add, {0.8f, 0.6f, 0.4f, 1.0f}, {0.7f, 0.7f, 0.7f, 1.0f}, {1, 1, 1, 1}),
                 {1.5f, 1.3f, 1.1f, 1.0f}, "blend add");
      return 0;
    }

    inline int blend_subtract_below_zero(int, const void* queue, const std::string&) {
      expect_all(run_blend(queue, DHCR_Subtract, {0.1f, 0.2f, 0.3f, 1.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {1, 1, 1, 1}),
                 {-0.4f, -0.3f, -0.2f, 1.0f}, "blend subtract");
      return 0;
    }

    inline int blend_normal_keeps_overlay(int, const void* queue, const std::string&) {
      expect_all(run_blend(queue, DHCR_Normal, {0.2f, 0.2f, 0.2f, 1.0f}, {2.0f, -0.5f, 3.0f, 1.0f}, {1, 1, 1, 1}),
                 {2.0f, -0.5f, 3.0f, 1.0f}, "blend normal");
      return 0;
    }

    inline int blend_opacity_not_clamped(int, const void* queue, const std::string&) {
      // add: result = 0.5 + 0.5 = 1.0; mix(base, result, 2.0) = 0.5 + 2*(1.0 - 0.5) = 1.5
      expect_all(run_blend(queue, DHCR_Add, {0.5f, 0.5f, 0.5f, 1.0f}, {0.5f, 0.5f, 0.5f, 1.0f}, {2, 2, 2, 1}),
                 {1.5f, 1.5f, 1.5f, 1.0f}, "blend opacity > 1");
      return 0;
    }

    /***
     * Stream kernel keeps the source color when impact is 0 and no transform is enabled
     */
    inline int stream_keeps_source_color(int, const void* queue, const std::string&) {
      auto source      = make_texture_2d(queue, PixelFormat::rgba32float);
      auto destination = make_texture_2d(queue, PixelFormat::rgba32float);
      auto lut         = TextureDesc{.width = 2, .height = 2, .depth = 2,
                                     .pixel_format = PixelFormat::rgba32float, .type = Type::i3d}.make(queue);

      const Rgba value = {2.0f, -0.5f, 5.0f, 1.0f};
      fill(queue, source, value);

      DHCR_GammaParameters gamma{};
      DHCR_LogParameters   log{};
      dehancer::float4x4   matrix{};
      DHCR_TransformDirection direction = DHCR_Forward;
      float impact = 0.0f;

      Function kernel(queue, "kernel_stream_transform_ext");
      kernel.execute([&](CommandEncoder& encoder) {
          encoder.set(source, 0);
          encoder.set(destination, 1);
          encoder.set(lut, 2);
          encoder.set(&gamma, sizeof(gamma), 3);
          encoder.set(&log, sizeof(log), 4);
          encoder.set(matrix, 5);
          encoder.set(matrix, 6);
          encoder.set(&direction, sizeof(direction), 7);
          encoder.set(false, 8);
          encoder.set(false, 9);
          encoder.set(impact, 10);
          return CommandEncoder::Size::From(destination);
      });

      expect_all(read_texels(destination), value, "stream transform passthrough");
      return 0;
    }

    /***
     * LUT samplers: out-of-range coordinates take the edge value (and never mirror)
     */
    inline Rgba sample_lut1d(const void* queue, const Texture& lut, float coord) {
      auto destination = make_texture_2d(queue, PixelFormat::rgba32float);
      Function kernel(queue, "kernel_hdr_lut1d_sample");
      kernel.execute([&](CommandEncoder& encoder) {
          encoder.set(lut, 0);
          encoder.set(destination, 1);
          encoder.set(coord, 2);
          return CommandEncoder::Size::From(destination);
      });
      return read_texels(destination).at(0);
    }

    inline Rgba sample_lut3d(const void* queue, const Texture& lut, const Rgba& coords) {
      auto destination = make_texture_2d(queue, PixelFormat::rgba32float);
      Function kernel(queue, "kernel_hdr_lut3d_sample");
      auto c = f4(coords);
      kernel.execute([&](CommandEncoder& encoder) {
          encoder.set(lut, 0);
          encoder.set(destination, 1);
          encoder.set(c, 2);
          return CommandEncoder::Size::From(destination);
      });
      return read_texels(destination).at(0);
    }

    inline int lut1d_edge_clamp(int, const void* queue, const std::string&) {
      // R channel ramp: first texel 0.0, last texel 1.0
      const std::vector<Rgba> data = {
              {0.0f, 0.0f, 0.0f, 1.0f}, {0.25f, 0.25f, 0.25f, 1.0f},
              {0.5f, 0.5f, 0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}};

      auto lut = TextureDesc{.width = 4, .height = 1, .depth = 1,
                             .pixel_format = PixelFormat::rgba32float, .type = Type::i1d}
              .make(queue, reinterpret_cast<const float*>(data.data()));

      // mirrored_repeat would give 0.375 at 1.5, 1.0 at -1.0, and 0.25..0.5 range at 2.5
      EXPECT_NEAR(sample_lut1d(queue, lut,  1.0f).r, 1.0f, kEps) << "coord 1.0";
      EXPECT_NEAR(sample_lut1d(queue, lut,  1.5f).r, 1.0f, kEps) << "coord 1.5";
      EXPECT_NEAR(sample_lut1d(queue, lut,  3.0f).r, 1.0f, kEps) << "coord 3.0";
      EXPECT_NEAR(sample_lut1d(queue, lut,  0.0f).r, 0.0f, kEps) << "coord 0.0";
      EXPECT_NEAR(sample_lut1d(queue, lut, -1.0f).r, 0.0f, kEps) << "coord -1.0";
      EXPECT_NEAR(sample_lut1d(queue, lut, -0.5f).r, 0.0f, kEps) << "coord -0.5";
      return 0;
    }

    inline int lut3d_edge_clamp(int, const void* queue, const std::string&) {
      // identity 2x2x2 LUT: value == normalized position (x -> r, y -> g, z -> b)
      std::vector<Rgba> data;
      for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
          for (int x = 0; x < 2; ++x)
            data.push_back({(float) x, (float) y, (float) z, 1.0f});

      auto lut = TextureDesc{.width = 2, .height = 2, .depth = 2,
                             .pixel_format = PixelFormat::rgba32float, .type = Type::i3d}
              .make(queue, reinterpret_cast<const float*>(data.data()));

      auto high = sample_lut3d(queue, lut, {3.0f, 2.5f, 1.5f, 0.0f});
      EXPECT_NEAR(high.r, 1.0f, kEps);
      EXPECT_NEAR(high.g, 1.0f, kEps);
      EXPECT_NEAR(high.b, 1.0f, kEps);

      auto low = sample_lut3d(queue, lut, {-3.0f, -2.5f, -1.5f, 0.0f});
      EXPECT_NEAR(low.r, 0.0f, kEps);
      EXPECT_NEAR(low.g, 0.0f, kEps);
      EXPECT_NEAR(low.b, 0.0f, kEps);

      // mixed: one channel out of range, the others inside
      auto mixed = sample_lut3d(queue, lut, {5.0f, 0.0f, 1.0f, 0.0f});
      EXPECT_NEAR(mixed.r, 1.0f, kEps);
      EXPECT_NEAR(mixed.g, 0.0f, kEps);
      EXPECT_NEAR(mixed.b, 1.0f, kEps);
      return 0;
    }

}  // namespace hdr_test

#define DEHANCER_HDR_TESTS(PLATFORM)                                                                   \
  namespace {                                                                                          \
    int hdr_devices_run = 0;                                                                           \
    void run_hdr(dh_test_on_devices_function block) {                                                  \
      hdr_devices_run = 0;                                                                             \
      run_on_devices(PLATFORM, [&](int n, const void* q, const std::string& p) {                       \
          ++hdr_devices_run;                                                                           \
          return block(n, q, p);                                                                       \
      });                                                                                              \
      EXPECT_GT(hdr_devices_run, 0) << "no " PLATFORM " devices available";                            \
    }                                                                                                  \
  }                                                                                                    \
  TEST(HDR, StorageFloat32Upload)       { run_hdr(hdr_test::storage_float32_upload); }                 \
  TEST(HDR, StorageFloat32Kernel)       { run_hdr(hdr_test::storage_float32_kernel); }                 \
  TEST(HDR, StorageFloat16Kernel)       { run_hdr(hdr_test::storage_float16_kernel); }                 \
  TEST(HDR, BlendAddAboveOne)           { run_hdr(hdr_test::blend_add_above_one); }                    \
  TEST(HDR, BlendSubtractBelowZero)     { run_hdr(hdr_test::blend_subtract_below_zero); }              \
  TEST(HDR, BlendNormalKeepsOverlay)    { run_hdr(hdr_test::blend_normal_keeps_overlay); }             \
  TEST(HDR, BlendOpacityNotClamped)     { run_hdr(hdr_test::blend_opacity_not_clamped); }              \
  TEST(HDR, StreamKeepsSourceColor)     { run_hdr(hdr_test::stream_keeps_source_color); }              \
  TEST(HDR, Lut1DEdgeClamp)             { run_hdr(hdr_test::lut1d_edge_clamp); }                       \
  TEST(HDR, Lut3DEdgeClamp)             { run_hdr(hdr_test::lut3d_edge_clamp); }
