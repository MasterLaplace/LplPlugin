-- /////////////////////////////////////////////////////////////////////////////
-- tests/ build configuration — Parity (determinism / regression) tests
-- /////////////////////////////////////////////////////////////////////////////

-- Every test-* binary is a test of `xmake test`, run from the repository root and judged by its exit
-- status: `xmake test` builds and runs them all, `xmake test 'test-procgen*/*'` the ones it names.
rule("laplace.test_binary")
    on_load(function (target)
        if target:kind() == "binary" and target:name():startswith("test-") then
            target:add("tests", "default", {rundir = os.projectdir()})
        end
    end)
rule_end()
add_rules("laplace.test_binary")

-- ─────────────────────────────────────────────────────────────────────────────
-- Fixed32 arithmetic parity
-- ─────────────────────────────────────────────────────────────────────────────
target("test-fixed32-parity")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math")
    add_files("parity/test_fixed32_parity.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- SPSC RingBuffer semantics (FIFO, boundaries, wraparound, move path)
-- ─────────────────────────────────────────────────────────────────────────────
target("test-ringbuffer-parity")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-container")
    add_files("parity/test_ringbuffer_parity.cpp")
target_end()

target("test-aligned-memory")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-memory", "lpl-platform")
    add_files("parity/test_aligned_memory.cpp")
target_end()

target("test-spinlock")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-concurrency")
    add_files("parity/test_spinlock.cpp")
target_end()

target("test-threadpool")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-concurrency")
    add_files("parity/test_threadpool.cpp")
target_end()

target("test-job-system")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-concurrency")
    add_files("parity/test_job_system.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Morton encoding/decoding roundtrip
-- ─────────────────────────────────────────────────────────────────────────────
target("test-morton-parity")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math")
    add_files("parity/test_morton_parity.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Physics integration determinism
-- ─────────────────────────────────────────────────────────────────────────────
target("test-physics-parity")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs")
    add_files("parity/test_physics_parity.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- The cube pile over 600 ticks: its landing and its settling, which no engine
-- test reaches
-- ─────────────────────────────────────────────────────────────────────────────
target("test-cube-pile-horizon")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-physics", "lpl-render", "lpl-samples")
    add_files("parity/test_cube_pile_horizon.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Water: the swell, its gradient, and the foam
-- ─────────────────────────────────────────────────────────────────────────────
target("test-water")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-render")
    add_files("parity/test_water.cpp")
target_end()

target("test-scene-document")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-editor")
    add_files("parity/test_scene_document.cpp")
target_end()

target("test-procgen")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-editor", "lpl-procgen")
    add_files("parity/test_procgen.cpp")
target_end()

target("test-procgen-passes")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_passes.cpp")
target_end()

target("test-procgen-climate")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_climate.cpp")
target_end()

target("test-procgen-shapegrammar")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_shapegrammar.cpp")
target_end()

target("test-procgen-liminal")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_liminal.cpp")
target_end()

target("test-procgen-caves")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_caves.cpp")
target_end()

target("test-cave-warren")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-engine")
    add_files("parity/test_cave_warren.cpp")
target_end()

target("test-procgen-streaming")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_streaming.cpp")
target_end()

target("test-procgen-higen")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_higen.cpp")
target_end()

target("test-heightfield-collision")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-engine")
    add_files("parity/test_heightfield_collision.cpp")
target_end()

target("test-map-mesh")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_map_mesh.cpp")
target_end()

target("test-ai")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-ai")
    add_files("parity/test_ai.cpp")
target_end()

target("test-ecology")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-ai", "lpl-ecology")
    add_files("parity/test_ecology.cpp")
target_end()

target("test-procgen-structures")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_structures.cpp")
target_end()

target("test-procgen-review")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_procgen_review.cpp")
target_end()

target("test-world-recipe")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_world_recipe.cpp")
target_end()

target("test-game-document")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-editor")
    add_files("parity/test_game_document.cpp")
target_end()

target("test-command-journal")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-editor")
    add_files("parity/test_command_journal.cpp")
target_end()

target("test-game-pack")
    set_kind("binary")
    set_group("tests")
    -- lpl-engine for engine::toEngineView / toWireView: the two halves of the view
    -- codec live there, and asserting a round trip means calling both of them.
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-pack", "lpl-editor", "lpl-ai", "lpl-ecology",
             "lpl-engine")
    add_files("parity/test_game_pack.cpp")
target_end()

target("test-scene-templates")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-editor")
    add_files("parity/test_scene_templates.cpp")
target_end()

target("test-editor-commands")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-editor", "lpl-procgen")
    add_files("parity/test_editor_commands.cpp")
target_end()

target("test-editor-session")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-editor", "lpl-procgen")
    add_files("parity/test_editor_session.cpp")
target_end()

target("test-reflection")
    set_kind("binary")
    set_group("tests")
    -- lpl-agent because the JSON-Schema emitter this test pins now lives there,
    -- where its second consumer (the GBNF grammar) is. One emitter, two callers.
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-agent")
    add_files("parity/test_reflection.cpp")
target_end()

target("test-simd-fixed-parity")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math")
    add_files("parity/test_simd_fixed_parity.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Authoritative tick allocation audit (diagnostic, NOT a parity gate)
-- ─────────────────────────────────────────────────────────────────────────────
target("test-tick-allocations")
    set_kind("binary")
    set_group("tests")
    set_symbols("debug")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-physics", "lpl-engine", "lpl-samples", "lpl-image", "lpl-render")
    add_ldflags("-rdynamic", {force = true})
    add_files("parity/test_tick_allocations.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- The benchmark's energy column: a counter that wraps, and a meter that never
-- reports a number it did not read.
-- ─────────────────────────────────────────────────────────────────────────────
target("test-energy-meter")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-bench")
    add_files("parity/test_energy_meter.cpp")
target_end()

-- What a benchmark run records: the commit it was built from, the class of machine it
-- ran on, and the JSON rows it writes.
target("test-bench-records")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-bench")
    add_files("parity/test_bench_records.cpp")
    add_rules("laplace.commit", {files = "parity/test_bench_records.cpp"})
target_end()

target("test-server-routing")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-engine", "lpl-net")
    add_files("parity/test_server_routing.cpp")
target_end()

target("test-transport-batching")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-net")
    add_files("parity/test_transport_batching.cpp")
target_end()

-- The process side of the Linux module's rings, against a file mapped as the module maps them.
target("test-kernel-transport")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-net")
    add_files("parity/test_kernel_transport.cpp")
target_end()

target("test-bitstream-quant")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-net")
    add_files("parity/test_bitstream_quant.cpp")
target_end()

target("test-entity-delta")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-net")
    add_files("parity/test_entity_delta.cpp")
target_end()

target("test-relevancy")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-net")
    add_files("parity/test_relevancy.cpp")
target_end()

target("test-interpolation")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-net")
    add_files("parity/test_interpolation.cpp")
target_end()

target("test-lag-compensation")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-net")
    add_files("parity/test_lag_compensation.cpp")
target_end()

target("test-desync")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-engine", "lpl-net")
    add_files("parity/test_desync.cpp")
target_end()

target("test-server-mesh")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-net")
    add_files("parity/test_server_mesh.cpp")
target_end()

target("test-config-profiles")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-engine", "lpl-net")
    add_files("parity/test_config_profiles.cpp")
target_end()

target("test-aoi")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-engine", "lpl-net")
    add_files("parity/test_aoi.cpp")
target_end()

target("test-reconciliation")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-engine", "lpl-net")
    add_files("parity/test_reconciliation.cpp")
target_end()

target("test-session-identity")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-engine", "lpl-net", "lpl-input")
    add_files("parity/test_session_identity.cpp")
target_end()

target("test-session-lifecycle")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-engine", "lpl-net", "lpl-input")
    add_files("parity/test_session_lifecycle.cpp")
target_end()

target("test-prop-materialization")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen")
    add_files("parity/test_prop_materialization.cpp")
target_end()

target("test-draw-order")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-render")
    add_files("parity/test_draw_order.cpp")
target_end()

target("test-procgen-chunking")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-procgen")
    add_files("parity/test_procgen_chunking.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Event bus: it knows whether anyone listens, through subscriptions and clears
-- ─────────────────────────────────────────────────────────────────────────────
target("test-event-bus")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core")
    add_files("parity/test_event_bus.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Octree: the hierarchy must agree with its own node bounds (cull invariant)
-- ─────────────────────────────────────────────────────────────────────────────
target("test-octree-cull")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-physics")
    add_files("parity/test_octree_cull.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Diffuse image-based lighting: the ambient term must depend on the normal
-- ─────────────────────────────────────────────────────────────────────────────
target("test-irradiance")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-render")
    add_files("parity/test_irradiance.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- View profile: a world's look as content, document -> pack -> engine
-- ─────────────────────────────────────────────────────────────────────────────
target("test-view-profile")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-procgen", "lpl-ecology", "lpl-pack", "lpl-editor", "lpl-engine")
    add_files("parity/test_view_profile.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Character controller: gravity, ground, walls, slopes, jump — and determinism
-- ─────────────────────────────────────────────────────────────────────────────
target("test-character-controller")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-procgen", "lpl-engine")
    add_files("parity/test_character_controller.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Gates for the new organs. Same rule as everywhere else in this file: assert a
-- property that can fail, not a signature that merely pins today's arithmetic.
--
-- A gate is declared here only once its source asserts something. A target whose
-- main() is `return 0` is worse than no target: the full validation discovers it, runs
-- it, and the absence of an "ALL PASS" line makes the whole battery red — or, if
-- it were taught to print that line, it would become a check that cannot fail,
-- the anti-pattern this repo has already paid for twice. So the scaffolding
-- sources of codec/, history/ and rosetta/ exist under parity/ without a target,
-- and each one is declared by the batch that fills it.
-- ─────────────────────────────────────────────────────────────────────────────
target("test-agent-tools")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-ecs", "lpl-procgen", "lpl-editor", "lpl-agent", "lpl-image")
    add_files("parity/test_agent_tools.cpp")
target_end()

target("test-herd-scent")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-procgen", "lpl-ai", "lpl-ecology", "lpl-engine")
    add_files("parity/test_herd_scent.cpp")
target_end()

target("test-agent-loop")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-ecs", "lpl-procgen", "lpl-editor", "lpl-agent", "lpl-engine")
    add_files("parity/test_agent_loop.cpp")
target_end()

target("test-pack-ecc")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs", "lpl-codec", "lpl-pack", "lpl-editor", "lpl-procgen")
    add_files("parity/test_pack_ecc.cpp")
target_end()

target("test-erasure-channel")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-codec")
    add_files("parity/test_erasure_channel.cpp")
target_end()

-- @warning The double-buffer contract had no test until a bug on top of it made five wrong hypotheses
-- possible. A base feature with no test is the one every future bug gets blamed on.
target("test-ecs-buffers")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-ecs")
    add_files("parity/test_ecs_buffers.cpp")
target_end()

-- @warning Every absolute day number in this one was computed with an independent tool, because
-- writing one by hand had already produced an off-by-one.
target("test-calendar")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-history")
    add_files("parity/test_calendar.cpp")
target_end()

-- @warning procgen::routeLeastCost had no caller anywhere in the tree, so it had no test either.
-- This covers the first one: the roads a corpus attests, laid across relief by the engine.
target("test-terrain-routes")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-procgen", "lpl-history", "lpl-engine")
    add_files("parity/test_terrain_routes.cpp")
target_end()

target("test-geo-projection")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-procgen")
    add_files("parity/test_geo_projection.cpp")
target_end()

-- The chronicle sample: the corpus, the attested roads and the walk, on real ground. It runs the
-- World for real against LinuxPlatform's framebuffer -- headless, and the only thing in the tree
-- that exercises HistorySystem, JourneySystem and the routing cascade together outside a fold.
target("test-chronicle-world")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-render", "lpl-procgen", "lpl-ecs", "lpl-ecology", "lpl-ai", "lpl-history",
             "lpl-engine", "lpl-samples", "lpl-platform")
    add_files("parity/test_chronicle_world.cpp")
    set_default(false)
target_end()

target("test-terrain-world")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-render", "lpl-procgen", "lpl-ecs", "lpl-ecology", "lpl-ai", "lpl-engine",
             "lpl-samples", "lpl-platform")
    add_files("parity/test_terrain_world.cpp")
    set_default(false)
target_end()

target("test-terrain-render")
    set_kind("binary")
    set_group("tests")
    -- lpl-samples for the include that type-checks samples::TerrainWorld: it is a plain
    -- class, so a host TU that merely includes it checks every one of its members, and
    -- until this target existed the kernel was the only thing that compiled them.
    add_deps("lpl-core", "lpl-math", "lpl-render", "lpl-procgen", "lpl-ecs", "lpl-ecology", "lpl-ai", "lpl-engine",
             "lpl-samples")
    add_files("parity/test_terrain_render.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Direct volume rendering: bricks, the resident mosaic, residency planning and
-- the marcher itself, against a synthetic field whose answer is known by hand.
-- ─────────────────────────────────────────────────────────────────────────────
target("test-voxel-raymarch")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-voxel")
    add_files("parity/test_voxel_raymarch.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Zarr: reading an array's own description and building chunk keys. The check
-- labels name each way that goes silently wrong.
-- ─────────────────────────────────────────────────────────────────────────────
target("test-zarr-array")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-zarr")
    add_files("parity/test_zarr_array.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Following a surface the samples only imply, and never finishing on the one
-- next to it -- the failure that produces a smooth, plausible, wrong path.
-- ─────────────────────────────────────────────────────────────────────────────
target("test-sheet-trace")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-voxel")
    add_files("parity/test_sheet_trace.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- The minimap: a map is the one picture whose being wrong is invisible, so
-- where it says the eye is gets checked against where the eye actually is.
-- ─────────────────────────────────────────────────────────────────────────────
target("test-minimap")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-core", "lpl-math", "lpl-voxel")
    add_files("parity/test_minimap.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- The engine tests: every LPL_TEST of tests/<module>/, in KTAP. A debug kernel
-- runs the same sources in ring 0, and its records must equal these.
-- ─────────────────────────────────────────────────────────────────────────────
target("test-engine")
    set_kind("binary")
    set_group("tests")
    add_deps("lpl-testing", "lpl-core", "lpl-math", "lpl-memory", "lpl-concurrency", "lpl-ecs", "lpl-physics",
             "lpl-image", "lpl-scene", "lpl-render", "lpl-samples", "lpl-procgen", "lpl-ai", "lpl-ecology",
             "lpl-codec", "lpl-rosetta", "lpl-history", "lpl-pack", "lpl-net", "lpl-engine")
    add_files("../testing/host/main.cpp", "*/*.cpp|parity/*.cpp")
target_end()

-- ─────────────────────────────────────────────────────────────────────────────
-- Every public header compiles on its own (#364). Each .hpp under
-- <module>/include/lpl/ gets a translation unit that includes it and nothing
-- else, generated into the build directory and compiled by headers-<module>
-- against that module's public interface. A header that only compiles after
-- another include fails here, and the failing unit is named after it.
--
-- A .inl is compiled through the header that includes it, and a .cuh needs nvcc:
-- neither is a header a caller includes alone.
--
-- `xmake build -g tests` and `xmake build -a` build these targets, a plain
-- `xmake` does not: they compile one unit per header, about as many units as
-- the rest of the build. `xmake build headers-engine` checks one module.
-- ─────────────────────────────────────────────────────────────────────────────

local kRepositoryRoot = path.directory(os.scriptdir())

-- Each header excused from compiling alone, by its path from the repository root, with the reason.
-- xmake refuses to load the project while an entry names no header, so the list cannot outlive what it
-- excuses.
local kHeadersExcusedFromCompilingAlone = {
    ["bci/include/lpl/bci/source/BrainFlowSource.hpp"] =
        "BrainFlow's bundled json.hpp fails -Wextra in C++23; only lpl-bci includes it, and builds with -Wall",
    ["bci/include/lpl/bci/source/LslSource.hpp"] =
        "lsl_cpp.h throws; only lpl-bci includes it, the one module built with -fexceptions",
    ["net/include/lpl/net/netcode/RollbackVerifier.hpp"] =
        "nothing includes it and it does not compile: it calls a formatting Log::warn that does not exist",
}

rule("laplace.header_alone")
    on_load(function (target)
        for header, reason in pairs(kHeadersExcusedFromCompilingAlone) do
            if not os.isfile(path.join(kRepositoryRoot, header)) then
                raise("tests/xmake.lua excuses %s from compiling alone (%s), but there is no such header", header,
                      reason)
            end
        end

        local module = target:values("header_alone.module")
        local include_dir = path.join(kRepositoryRoot, module, "include")
        local headers = os.files(path.join(include_dir, "lpl", "**.hpp"))
        if #headers == 0 then
            raise("%s has an include/lpl/ directory but no header in it to compile", module)
        end

        for _, header in ipairs(headers) do
            local include_path = path.unix(path.relative(header, include_dir))
            if not kHeadersExcusedFromCompilingAlone[module .. "/include/" .. include_path] then
                local unit = path.join(target:autogendir(), include_path .. ".cpp")
                local text = "#include <" .. include_path .. ">\n"
                if not os.isfile(unit) or io.readfile(unit) ~= text then
                    io.writefile(unit, text)
                end
                target:add("files", unit)
            end
        end
    end)
rule_end()

for _, include_dir in ipairs(os.dirs(path.join(kRepositoryRoot, "*", "include", "lpl"))) do
    local module = path.filename(path.directory(path.directory(include_dir)))
    target("headers-" .. module)
        set_kind("object")
        set_group("tests")
        set_default(false)
        add_deps("lpl-" .. module)
        add_rules("laplace.header_alone")
        set_values("header_alone.module", module)
    target_end()
end
