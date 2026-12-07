//
// Created by denn on 30.12.2020.
//

#pragma once

#ifndef DEHANCER_CUDA_TEXTURE_KERNELS_H
#define DEHANCER_CUDA_TEXTURE_KERNELS_H

#include <cuda.h>
#include <cuda_fp16.h>



/***
 * Half textures keep raw IEEE 754 binary16 bits in ushort4 storage.
 * No normalization or clamping is applied, so values outside 0..1 survive.
 */
__device__ __forceinline__ float4 dehancer_half4_to_float4(ushort4 u) {
  return make_float4(__half2float(__ushort_as_half(u.x)),
                     __half2float(__ushort_as_half(u.y)),
                     __half2float(__ushort_as_half(u.z)),
                     __half2float(__ushort_as_half(u.w)));
}

__device__ __forceinline__ ushort4 dehancer_float4_to_half4(float4 c) {
  return make_ushort4(__half_as_ushort(__float2half_rn(c.x)),
                      __half_as_ushort(__float2half_rn(c.y)),
                      __half_as_ushort(__float2half_rn(c.z)),
                      __half_as_ushort(__float2half_rn(c.w)));
}

namespace dehancer {
    
    namespace nvcc {
        
        enum class Type:int {
            i1d = 0,
            i2d,
            i3d
        };
        
        enum class PixelFormat:int {
            rgba16float = 0,
            rgba32float,
            rgba8uint,
            rgba16uint,
            rgba32uint
        };
        
        struct texture {
#ifndef CUDA_KERNEL
            __host__ [[nodiscard]] virtual const cudaArray *get_contents() const = 0;
            __host__ [[nodiscard]] virtual cudaArray *get_contents() = 0;
            __host__ [[nodiscard]] virtual const std::string& get_label() const = 0 ;
            __host__ virtual void set_label(const std::string& label) = 0;
            __host__ virtual Type get_type() = 0;
            __host__ virtual PixelFormat get_pixel_format() = 0;
#endif
            __device__ [[nodiscard]] virtual size_t get_width() const = 0;
            __device__ [[nodiscard]] virtual size_t get_height() const = 0;
            __device__ [[nodiscard]] virtual size_t get_depth() const = 0 ;
            __device__ [[nodiscard]] virtual bool is_half() const {return false;} ;
        
#ifndef CUDA_KERNEL
            __host__ virtual ~texture() = default;
#endif
        };
      
    }
}

#endif