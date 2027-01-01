/**
 * @file cstdlib.hpp
 * @brief Portable heap-management umbrella. Hosted: lpl::pmr aliases std::, but for the aligned
 *        blocks of Windows. Kernel: routes to the kernel heap allocator (kmalloc / kfree).
 *
 * This is the dependency-injection seam for raw byte allocation used by the
 * engine's custom allocators (ArenaAllocator slab, PinnedAllocator fallback).
 * On the kernel target there is no hosted C runtime: malloc/free map onto the
 * kernel heap facade declared in <kernel/memory/heap.h> (kmalloc/kfree).
 *
 * A block of aligned_alloc goes back through aligned_free, never through free: on
 * Windows free corrupts the heap with it, and no other target shows the mistake.
 *
 * Alignment contract (kernel arm): kmalloc guarantees 8-byte alignment. aligned_alloc
 * returns nullptr for more: over-aligned requests (alignment > 8) are NOT serviced
 * here and must go through the C++ aligned operator new path instead.
 *
 * Call sites must use lpl::pmr::malloc / free / aligned_alloc / aligned_free, never
 * std::, so the routing stays a single edit.
 */
#pragma once

#ifndef LPL_STD_CSTDLIB_HPP
#    define LPL_STD_CSTDLIB_HPP

#    include <lpl/core/Platform.hpp>

#    if LPL_TARGET_KERNEL
extern "C" {
void *kmalloc(__SIZE_TYPE__ size);
void kfree(void *ptr);
}

namespace lpl::pmr {

[[nodiscard]] inline void *malloc(__SIZE_TYPE__ size) noexcept { return ::kmalloc(size); }

inline void free(void *ptr) noexcept { ::kfree(ptr); }

/**
 * @brief Allocates @p size bytes from the kernel heap.
 * @return The block, or nullptr when @p alignment is above the 8 bytes kmalloc guarantees.
 */
[[nodiscard]] inline void *aligned_alloc(__SIZE_TYPE__ alignment, __SIZE_TYPE__ size) noexcept
{
    return alignment <= 8u ? ::kmalloc(size) : nullptr;
}

/**
 * @brief Releases a block of aligned_alloc.
 */
inline void aligned_free(void *ptr) noexcept { ::kfree(ptr); }

} // namespace lpl::pmr
#    else
#        include <cstdlib>
#        if defined(LPL_OS_WINDOWS)
#            include <malloc.h>
#        endif
namespace lpl::pmr {
using ::std::free;
using ::std::malloc;

#        if defined(LPL_OS_WINDOWS)
/**
 * @brief Allocates @p size bytes aligned on @p alignment, a power of two: the C runtime of Windows
 *        has no std::aligned_alloc.
 */
[[nodiscard]] inline void *aligned_alloc(::std::size_t alignment, ::std::size_t size) noexcept
{
    return ::_aligned_malloc(size, alignment);
}

/**
 * @brief Releases a block of aligned_alloc.
 */
inline void aligned_free(void *ptr) noexcept { ::_aligned_free(ptr); }
#        else
using ::std::aligned_alloc;

/**
 * @brief Releases a block of aligned_alloc.
 */
inline void aligned_free(void *ptr) noexcept { ::std::free(ptr); }
#        endif
} // namespace lpl::pmr
#    endif

#endif // LPL_STD_CSTDLIB_HPP
