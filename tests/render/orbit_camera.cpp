#include <lpl/math/Mat4.hpp>
#include <lpl/render/OrbitCamera.hpp>
#include <lpl/testing/Test.hpp>

LPL_TEST_SUITE(orbit_camera);

namespace {

constexpr lpl::core::f32 kPitch = 0.3f;
constexpr lpl::core::f32 kTilt = 0.2f;

/**
 * @brief The frame of a camera at @ref kPitch, tilted by @p radians.
 */
[[nodiscard]] lpl::render::CameraBasis tiltedFrame(bool firstPerson, lpl::core::f32 radians)
{
    lpl::render::OrbitCamera camera{};
    lpl::math::Mat4<lpl::core::f32> view{};

    camera.setFirstPerson(firstPerson);
    camera.setPitch(kPitch);
    camera.tilt(radians);
    return camera.frame(0.0f, view);
}

} // namespace

/**
 * @brief A positive tilt looks further up in first person, and a negative one further down.
 */
LPL_TEST(a_positive_tilt_looks_up_in_first_person)
{
    const lpl::core::f32 level = tiltedFrame(true, 0.0f).forward.y;

    test.check(tiltedFrame(true, kTilt).forward.y > level, "a positive tilt raises the view");
    test.check(tiltedFrame(true, -kTilt).forward.y < level, "a negative tilt lowers it");
}

/**
 * @brief A positive tilt lifts the orbit's eye, and a negative one brings it down.
 */
LPL_TEST(a_positive_tilt_lifts_the_eye_in_orbit)
{
    const lpl::core::f32 level = tiltedFrame(false, 0.0f).eye.y;

    test.check(tiltedFrame(false, kTilt).eye.y > level, "a positive tilt lifts the eye");
    test.check(tiltedFrame(false, -kTilt).eye.y < level, "a negative tilt brings it down");
}
