"""Pure-Python unit tests for the Isaac Lab 3.0 WXYZ -> XYZW quaternion migration.

These tests deliberately do NOT import ``isaaclab`` or ``pxr`` so they can run in
CI / a plain virtualenv without Isaac Sim. They guard three things:

1. Every migrated hard-coded quaternion literal equals its pre-migration WXYZ value
   reindexed ``(w, x, y, z) -> (x, y, z, w)`` (i.e. ``[1, 2, 3, 0]``). This catches a
   typo in any of the reordered literals.
2. The runtime ``get_prim_pos_rot`` assembly order in ``utils/general_assets.py``
   produces XYZW (imaginary-first, real-last) and the orthonormalize-fallback is the
   XYZW identity ``[0, 0, 0, 1]``. The ordering logic is replicated against a tiny
   fake of the USD ``GfQuat`` API so it can be exercised without launching the app.
3. The cloth-boundary convention bridge in ``enhance/envs/mdp/events.py`` round-trips
   a core WXYZ quaternion through Lab XYZW math and back without corrupting the
   rotation (``convert_quat`` is a pure reindex, replicated here).
"""


def wxyz_to_xyzw(q):
    """Reindex a stored WXYZ tuple (w, x, y, z) to XYZW (x, y, z, w)."""
    w, x, y, z = q
    return (x, y, z, w)


def xyzw_to_wxyz(q):
    """Reindex an XYZW tuple (x, y, z, w) to WXYZ (w, x, y, z) — inverse of wxyz_to_xyzw."""
    x, y, z, w = q
    return (w, x, y, z)


# (file, label, original WXYZ literal, migrated XYZW literal as written in source)
MIGRATED_LITERALS = [
    # assets/robots/lerobot.py
    ("lerobot.py", "SO-101 base init_state", (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 0.0)),
    ("lerobot.py", "LeKiwi base init_state", (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    # tasks/template/single_arm_env_cfg.py
    (
        "single_arm_env_cfg.py",
        "wrist cam (ros)",
        (-0.404379, -0.912179, -0.0451242, 0.0486914),
        (-0.912179, -0.0451242, 0.0486914, -0.404379),
    ),
    (
        "single_arm_env_cfg.py",
        "front cam (ros)",
        (0.1650476, -0.9862856, 0.0, 0.0),
        (-0.9862856, 0.0, 0.0, 0.1650476),
    ),
    # tasks/template/bi_arm_env_cfg.py
    (
        "bi_arm_env_cfg.py",
        "left wrist cam (ros)",
        (-0.404379, -0.912179, -0.0451242, 0.0486914),
        (-0.912179, -0.0451242, 0.0486914, -0.404379),
    ),
    (
        "bi_arm_env_cfg.py",
        "right wrist cam (ros)",
        (-0.404379, -0.912179, -0.0451242, 0.0486914),
        (-0.912179, -0.0451242, 0.0486914, -0.404379),
    ),
    (
        "bi_arm_env_cfg.py",
        "top cam (ros)",
        (0.1650476, -0.9862856, 0.0, 0.0),
        (-0.9862856, 0.0, 0.0, 0.1650476),
    ),
    # tasks/template/lekiwi_env_cfg.py
    (
        "lekiwi_env_cfg.py",
        "jaw FrameTransformer offset",
        (0.96593, 0.25882, 0.0, 0.0),
        (0.25882, 0.0, 0.0, 0.96593),
    ),
    (
        "lekiwi_env_cfg.py",
        "wrist cam (opengl)",
        (0.91218, -0.40438, 0.04869, 0.04512),
        (-0.40438, 0.04869, 0.04512, 0.91218),
    ),
    (
        "lekiwi_env_cfg.py",
        "front cam (opengl)",
        (0.64279, 0.76604, 0.0, 0.0),
        (0.76604, 0.0, 0.0, 0.64279),
    ),
    # tasks/lift_cube/lift_cube_env_cfg.py
    (
        "lift_cube_env_cfg.py",
        "front cam (opengl)",
        (0.77337, 0.55078, -0.2374, -0.20537),
        (0.55078, -0.2374, -0.20537, 0.77337),
    ),
]


def test_all_migrated_literals_are_correct_reindex():
    """Each migrated literal must equal its WXYZ source reindexed [1, 2, 3, 0].

    Note: this guards the *author's* hand-written reorder table above (the WXYZ ->
    XYZW literals as transcribed into this test), not the live values in the source
    files. It catches a typo in the reorder, not drift between source and table.
    """
    for fname, label, wxyz, migrated in MIGRATED_LITERALS:
        expected = wxyz_to_xyzw(wxyz)
        assert migrated == expected, f"{fname}: {label}: expected {expected}, got {migrated}"


# --- get_prim_pos_rot runtime-boundary ordering ---------------------------------


class _FakeGfQuat:
    """Minimal stand-in for pxr.Gf.Quat* (real-first / WXYZ API)."""

    def __init__(self, w, x, y, z):
        self._w = w
        self._imag = (x, y, z)

    def GetReal(self):
        return self._w

    def GetImaginary(self):
        return self._imag


def _assemble_rot_xyzw(rot):
    """Replicates the assembly in get_prim_pos_rot (imaginary-first => XYZW)."""
    return [rot.GetImaginary()[0], rot.GetImaginary()[1], rot.GetImaginary()[2], rot.GetReal()]


def test_get_prim_pos_rot_assembly_is_xyzw():
    """USD quat (WXYZ API) must be assembled imaginary-first (XYZW) for Lab 3.0."""
    # A USD quat carrying a 180deg-about-Z rotation: w=0, (x,y,z)=(0,0,1).
    rot = _FakeGfQuat(0.0, 0.0, 0.0, 1.0)
    assert _assemble_rot_xyzw(rot) == [0.0, 0.0, 1.0, 0.0]

    # Identity USD quat: w=1, imag=(0,0,0) -> XYZW identity (0,0,0,1).
    identity = _FakeGfQuat(1.0, 0.0, 0.0, 0.0)
    assert _assemble_rot_xyzw(identity) == [0.0, 0.0, 0.0, 1.0]


def test_get_prim_pos_rot_fallback_is_xyzw_identity():
    """The orthonormalize-failure fallback must be the XYZW identity [0, 0, 0, 1]."""
    fallback = [0, 0, 0, 1]
    # It must equal the WXYZ identity [1,0,0,0] reindexed to XYZW.
    assert fallback == list(wxyz_to_xyzw((1, 0, 0, 0)))


# --- cloth-boundary convention bridge (events.randomize_particle_object_uniform) -----


def test_cloth_quat_boundary_roundtrip_preserves_rotation():
    """The cloth boundary (events.randomize_particle_object_uniform) reads a core WXYZ quat,
    converts to XYZW for Lab math (``quat_mul`` with an XYZW orientation delta), then converts
    back to WXYZ for the core set_world_poses.

    ``math_utils.convert_quat`` is just a reindex, so we replicate it pure-python here, compose
    a known core WXYZ orientation with a NON-identity delta through the XYZW bridge, and verify
    the bridged result equals the same composition done entirely WXYZ-native. Using a non-identity
    delta means this exercises the real WXYZ->XYZW->quat_mul->WXYZ algebra rather than degenerating
    into a reindex-and-its-inverse (which holds for any delta, identity included).

    Live ``math_utils`` (real ``convert_quat`` / ``quat_mul``) validation requires Isaac Sim 6.0
    and is deferred to the runtime hand-off; this guards the pure convention bridging only.
    """
    import math

    # Base orientation: 90° about Z (core WXYZ).
    c, s = math.cos(math.radians(45)), math.sin(math.radians(45))
    cloth_wxyz = (c, 0.0, 0.0, s)

    # Non-identity orientation delta: 60° about X. Expressed in BOTH conventions so we can
    # compose natively in WXYZ (reference) and via the XYZW bridge (system under test).
    cd, sd = math.cos(math.radians(30)), math.sin(math.radians(30))
    delta_wxyz = (cd, sd, 0.0, 0.0)
    delta_xyzw = wxyz_to_xyzw(delta_wxyz)

    # --- system under test: the events.py bridge ---
    # 1. core WXYZ -> Lab XYZW
    lab_xyzw = wxyz_to_xyzw(cloth_wxyz)
    # 2. compose in XYZW (mirrors quat_mul(ori_xyzw, delta_xyzw) in events.py)
    composed_xyzw = _quat_mul_xyzw(lab_xyzw, delta_xyzw)
    # 3. Lab XYZW -> core WXYZ for set_world_poses
    bridged_wxyz = xyzw_to_wxyz(composed_xyzw)

    # --- independent reference: compose entirely WXYZ-native ---
    ref_wxyz = _quat_mul_wxyz(cloth_wxyz, delta_wxyz)

    for a, b in zip(bridged_wxyz, ref_wxyz):
        assert abs(a - b) < 1e-9, f"bridge != WXYZ-native composition: {bridged_wxyz} != {ref_wxyz}"

    # Sanity: the non-identity delta actually changed the orientation (guards against a
    # silently-identity delta that would make the test trivial again).
    assert any(abs(a - b) > 1e-6 for a, b in zip(bridged_wxyz, cloth_wxyz))


def _quat_mul_xyzw(q1, q2):
    """Hamilton product of two XYZW quaternions (mirrors math_utils.quat_mul ordering)."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def _quat_mul_wxyz(q1, q2):
    """Hamilton product of two WXYZ quaternions (convention-independent reference)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )
