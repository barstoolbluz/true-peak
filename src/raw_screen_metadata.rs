//! Generated native-input screening metadata for Fast066V2 / HQ1024V1.
//!
//! The authority is the exact derivation in `qualification/generate_raw_screen_metadata.py`.
//! Frozen coefficient source SHA-256:
//! da8631691a885fd6ee50c6d1576967766b9a30063b4db7070eabc65e52dd9b03

/// Upper bound on the second-antiderivative residual coefficient norm.
pub(crate) const RAW_A_UPPER: f64 = f64::from_bits(0x3ff0_2862_ce0a_817f);
/// Upper bound on the two affine-defect coefficients.
pub(crate) const RAW_B_UPPER: f64 = f64::from_bits(0x3cb0_e1ad_dafb_5faa);

/// Downward-rounded linear ratio corresponding to 0.01 dB.
///
/// This is deliberately private: the public Fast tier has no interval objective.
pub(crate) const FAST_ACCEPT_RATIO_DOWN: f64 = f64::from_bits(0x3ff0_04b7_e9b5_ce5c);
