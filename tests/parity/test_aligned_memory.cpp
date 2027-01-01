#include <lpl/memory/ArenaAllocator.hpp>
#include <lpl/memory/PoolAllocator.hpp>
#include <lpl/memory/StackAllocator.hpp>
#include <lpl/platform/linux/LinuxPlatform.hpp>
#include <lpl/std/cstdlib.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {

int checks = 0;
int failures = 0;

void expect(bool condition, const char *what)
{
    ++checks;
    if (condition)
        return;
    ++failures;
    std::printf("  FAIL  %s\n", what);
}

/** @brief A type malloc does not align. */
struct alignas(64) CacheLine {
    unsigned char bytes[64]; /**< Its content. */
};

bool isAligned(const void *block, lpl::core::usize alignment)
{
    return block != nullptr && reinterpret_cast<std::uintptr_t>(block) % alignment == 0u;
}

/**
 * @brief aligned_alloc aligns every block, and aligned_free takes each of them back.
 *
 * The blocks of one alignment are held together: a heap that ignores the alignment aligns one of
 * them by chance, never all.
 */
void checkTheAlignedPair()
{
    constexpr lpl::core::usize kSmallestAlignment = 16u;
    constexpr lpl::core::usize kLargestAlignment = 4096u;

    for (lpl::core::usize alignment = kSmallestAlignment; alignment <= kLargestAlignment; alignment *= 2u)
    {
        std::array<void *, 32> blocks{};
        bool everyBlockIsAligned = true;
        for (void *&block : blocks)
        {
            block = lpl::pmr::aligned_alloc(alignment, 2u * alignment);
            everyBlockIsAligned = everyBlockIsAligned && isAligned(block, alignment);
            if (block != nullptr)
                std::memset(block, 0xA5, 2u * alignment);
        }
        expect(everyBlockIsAligned, "aligned_alloc aligns every block it gives");
        for (void *block : blocks)
            lpl::pmr::aligned_free(block);
    }
    lpl::pmr::aligned_free(nullptr);
}

/**
 * @brief A pool aligns its objects on their type, and releases its block.
 *
 * Several pools are held together, for the same reason as the blocks above.
 */
void checkThePool()
{
    using Pool = lpl::memory::PoolAllocator<CacheLine>;
    constexpr lpl::core::usize kObjects = 8u;
    std::array<std::unique_ptr<Pool>, 8> pools;
    bool everyObjectIsAligned = true;

    for (std::unique_ptr<Pool> &pool : pools)
    {
        pool = std::make_unique<Pool>(kObjects);
        for (lpl::core::usize acquired = 0u; acquired < kObjects; ++acquired)
        {
            CacheLine *const object = pool->acquire();
            everyObjectIsAligned = everyObjectIsAligned && isAligned(object, alignof(CacheLine));
            if (object != nullptr)
                std::memset(object, 0xA5, sizeof(CacheLine));
        }
    }
    expect(everyObjectIsAligned, "a pool aligns every object on its type");
    expect(pools.front()->acquire() == nullptr, "and gives nothing once it is empty");
}

/**
 * @brief The arena and the stack align what they hand out, and release the block they own.
 */
template <typename Allocator> void checkAnAllocatorThatOwnsItsBlock(const char *what)
{
    constexpr lpl::core::usize kCapacity = 1024u;
    Allocator allocator(kCapacity);
    void *const byte = allocator.allocate(1u, 1u);
    void *const line = allocator.allocate(sizeof(CacheLine), alignof(CacheLine));

    if (line != nullptr)
        std::memset(line, 0xA5, sizeof(CacheLine));
    expect(allocator.ownsPtr(byte) && allocator.ownsPtr(line) && isAligned(line, alignof(CacheLine)), what);
}

/**
 * @brief The memory of the host platform aligns a block whose size is not a multiple of it.
 */
void checkTheHostPlatform()
{
    constexpr lpl::core::usize kSize = 5000u;
    constexpr lpl::core::usize kAlignment = 256u;
    lpl::platform::linux_host::LinuxMemoryBackend memory;
    void *const block = memory.reserve(kSize, kAlignment);

    expect(isAligned(block, kAlignment), "the platform aligns the block it reserves");
    if (block != nullptr)
        std::memset(block, 0xA5, kSize);
    memory.release(block, kSize);
}

} // namespace

/**
 * @brief Aligned memory on every host. On Windows, a block released by the wrong function ends the
 *        process, so reaching the verdict is a check there.
 */
int main()
{
    checkTheAlignedPair();
    checkThePool();
    checkAnAllocatorThatOwnsItsBlock<lpl::memory::ArenaAllocator>("the arena aligns what it hands out");
    checkAnAllocatorThatOwnsItsBlock<lpl::memory::StackAllocator>("the stack aligns what it hands out");
    checkTheHostPlatform();

    if (failures == 0)
        std::printf("ALL PASS (0 failures, %d checks)\n", checks);
    else
        std::printf("%d FAILURE(S) out of %d checks\n", failures, checks);
    return failures == 0 ? 0 : 1;
}
