#include <lpl/engine/CharacterController.hpp>
#include <lpl/testing/Test.hpp>

LPL_TEST_SUITE(character_controller);

namespace {

/**
 * @struct Side
 * @brief One side of a cell, and the intent that walks a body facing -z across it.
 */
struct Side {
    lpl::core::i32 x;
    lpl::core::i32 z;
    lpl::core::i32 forward;
    lpl::core::i32 strafe;
};

constexpr Side kSides[4] = {
    {0,  -1, 1,  0 },
    {0,  1,  -1, 0 },
    {-1, 0,  0,  -1},
    {1,  0,  0,  1 }
};

/**
 * @struct OneSideRaised
 * @brief Flat ground, but for one side of the cell (0, 0) that stands @ref rise higher.
 */
struct OneSideRaised {
    Side side;
    lpl::math::Fixed32 rise;

    [[nodiscard]] lpl::math::Fixed32 operator()(lpl::core::i32 x, lpl::core::i32 z) const noexcept
    {
        return x == side.x && z == side.z ? rise : lpl::math::Fixed32{};
    }
};

[[nodiscard]] bool isOpen(const OneSideRaised &ground)
{
    return lpl::engine::CharacterController::isOpenGround(lpl::engine::CharacterParams{}, 0, 0, ground);
}

/**
 * @brief Whether a body in the middle of the cell (0, 0) leaves it when it walks across @p side for a second.
 */
[[nodiscard]] bool walksOut(const OneSideRaised &ground, const Side &side)
{
    const lpl::math::Fixed32 middle = lpl::math::Fixed32::fromFloat(0.5f);
    const lpl::math::Fixed32 step = lpl::math::Fixed32::fromFloat(1.0f / 60.0f);
    const auto space = [&ground](lpl::core::i32 x, lpl::core::i32 z, lpl::math::Fixed32) {
        return lpl::procgen::surfaceSpan(ground(x, z));
    };
    const lpl::engine::CharacterParams params{};
    lpl::engine::CharacterIntent intent{};
    lpl::engine::CharacterController body;

    intent.forward = lpl::math::Fixed32::fromInt(side.forward);
    intent.strafe = lpl::math::Fixed32::fromInt(side.strafe);
    body.placeAt(middle, middle, lpl::math::Fixed32{}, space);
    for (lpl::core::u32 tick = 0u; tick < 60u; ++tick)
        body.step(params, intent, step, space);
    return body.x().toInt() != 0 || body.z().toInt() != 0;
}

} // namespace

/**
 * @brief A cell is open ground when the body walks off it by every side, and a wall on any one side closes it.
 */
LPL_TEST(open_ground_is_what_the_body_walks_out_of)
{
    const lpl::engine::CharacterParams params{};
    const lpl::math::Fixed32 wall = params.stepHeight + lpl::math::Fixed32::fromFloat(0.01f);

    for (const Side &side : kSides)
    {
        const OneSideRaised kerbed{side, params.stepHeight};
        const OneSideRaised walled{side, wall};

        test.check(isOpen(kerbed) && walksOut(kerbed, side), "a step the body climbs leaves the cell open");
        test.check(!isOpen(walled) && !walksOut(walled, side), "a rise that stops the body closes it");
    }
}

/**
 * @brief A drop steeper than the body can stand on closes the cell, on any side.
 */
LPL_TEST(open_ground_has_no_cliff_beside_it)
{
    const lpl::engine::CharacterParams params{};
    const lpl::math::Fixed32 cliff = params.maxSlope + lpl::math::Fixed32::fromFloat(0.01f);

    for (const Side &side : kSides)
    {
        test.check(isOpen({side, -params.maxSlope}), "a slope the body stands on leaves the cell open");
        test.check(!isOpen({side, -cliff}), "a steeper one closes it");
    }
}
