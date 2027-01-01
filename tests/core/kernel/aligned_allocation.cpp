#include <lpl/std/cstdlib.hpp>
#include <lpl/testing/Test.hpp>

LPL_TEST_SUITE(aligned_allocation);

/**
 * @brief The kernel heap aligns on eight bytes: a wider alignment is refused, not ignored.
 */
LPL_TEST(refuses_an_alignment_the_heap_does_not_give)
{
    void *const aligned = lpl::pmr::aligned_alloc(8u, 64u);
    void *const overAligned = lpl::pmr::aligned_alloc(16u, 64u);

    test.check(aligned != nullptr && reinterpret_cast<lpl::core::usize>(aligned) % 8u == 0u,
               "a block aligned on eight bytes is given");
    test.check(overAligned == nullptr, "a block aligned on sixteen is refused");

    lpl::pmr::aligned_free(aligned);
    lpl::pmr::aligned_free(overAligned);
}
