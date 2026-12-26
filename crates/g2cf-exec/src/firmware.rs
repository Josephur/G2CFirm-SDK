// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline per-role firmware selection for Gaudi 2 SCAL 1.24.2.
//!
//! A site can define a baseline, then pass [Overrides::layer] to its
//! caller. Overriding one slot leaves every other selection unchanged.
//! [Overrides::verify] returns a checked [Plan] for a private directory.
//! Planning requires no installation, process environment changes or device.
//! Unix callers can separately stage a plan for a child process. An independent
//! ABI requires a matching host implementation. Existing typed runtime entry
//! points continue to enforce their original release pins.
//!
//! ```
//! use g2cf_exec::firmware::{Abi, Base, Choice, External, Overrides, Role};
//!
//! let site = Overrides::new(Base::G2cfCompute);
//! let mut request = site.layer();
//! let previous = request.image(Role::Tpc)?.sha256();
//! // Illustrative only. Get the real pin and ABI from an independent release.
//! let custom = External::new("local_tpc.bin", [7;32], Abi {
//!     magic: 0x31435058, version: 1, caps: 1, control_offset: 0x3000,
//! })?;
//! request.set_if(&[(Role::Tpc, previous, Choice::External(custom))])?;
//! assert_eq!(request.image(Role::Tpc)?.filename(), "local_tpc.bin");
//! request.set(Role::Tpc, Choice::Inherit)?;
//! assert_eq!(request.image(Role::Tpc)?.sha256(), previous);
//! # Ok::<(), g2cf_exec::firmware::Error>(())
//! ```

mod catalog;
#[cfg(unix)]
mod deployment;
mod image;
mod json;
#[cfg(test)]
mod tests;

pub use catalog::Role;
#[cfg(unix)]
pub use deployment::Deployment;
use std::{fmt, io};

const COUNT: usize = Role::ALL.len();

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    UnknownRole,
    Filename,
    InvalidDigest,
    InvalidTag,
    InvalidDiscovery,
    Unavailable(Role),
    DuplicateRole(Role),
    DuplicateName(Role, Role),
    Condition(Role),
    Read(Role, io::Error),
    Size(Role),
    Digest(Role),
    Header(Role),
    Mirror(Role),
    Vector(Role),
    Dccm(Role),
    Abi(Role),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (role, problem) = match self {
            Self::UnknownRole => return f.write_str("unknown SCAL firmware role"),
            Self::Filename => return f.write_str("unsafe or reserved firmware filename"),
            Self::InvalidDigest => return f.write_str("expected a nonzero SHA-256 digest"),
            Self::InvalidTag => return f.write_str("invalid guarded version tag"),
            Self::InvalidDiscovery => return f.write_str("invalid NIC discovery prefix"),
            Self::DuplicateName(a, b) => {
                return write!(f, "same filename for {} and {}", a.key(), b.key());
            }
            Self::Read(role, err) => {
                return write!(f, "cannot read {} firmware ({err})", role.key());
            }
            Self::Unavailable(r) => (r, "no G2CF pin for this slot in this catalog"),
            Self::DuplicateRole(r) => (r, "duplicate conditional selection"),
            Self::Condition(r) => (r, "previous SHA-256 differs"),
            Self::Size(r) => (r, "wrong wrapped file size"),
            Self::Digest(r) => (r, "SHA-256 mismatch"),
            Self::Header(r) => (r, "wrong role class or noncanonical SCAL header"),
            Self::Mirror(r) => (r, "missing or inconsistent HBM header mirror"),
            Self::Vector(r) => (r, "invalid reset or trap vector"),
            Self::Dccm(r) => (r, "initial DCCM is nonzero"),
            Self::Abi(r) => (r, "invalid or mismatched ABI tag"),
        };
        write!(f, "{} firmware has {problem}", role.key())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read(_, e) => Some(e),
            _ => None,
        }
    }
}

/// Parse a complete, independent SHA-256 pin. No whitespace or prefixes.
pub fn digest(hex: &str) -> Result<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::InvalidDigest);
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|_| Error::InvalidDigest)?;
    }
    if out == [0; 32] {
        return Err(Error::InvalidDigest);
    }
    Ok(out)
}

/// Caller-defined identity embedded as four little-endian words at HBM
/// offset `0x80`. The private control prefix begins at `control_offset`
/// bytes from the core's DCCM base.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Abi {
    pub magic: u32,
    pub version: u32,
    pub caps: u32,
    pub control_offset: u32,
}

/// An explicit release pin. Authenticate the digest and declared ABI
/// independently of the supplied bytes. The wrapper cannot prove behavior.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct External {
    filename: String,
    sha256: [u8; 32],
    abi: Abi,
    tag: Option<GuardedTag>,
    discovery: Option<NicDiscovery>,
    zero_kind_arc_word: Option<u32>,
}

/// Read-only boot discovery for a caller-supplied NIC in a DAG session.
/// Both values are in 32-bit words relative to the declared control offset.
/// The trusted release must describe a contiguous, side-effect-free prefix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NicDiscovery {
    /// Number of words exposed to the boot validator, from 8 through 32.
    pub words: u32,
    /// Index of the private heartbeat, after the stable identity words.
    pub heartbeat_word: u32,
}

/// An existing image can publish a version using the four little-endian
/// words `[marker, magic, version, !marker]`. The control offset is an
/// independent release declaration. No capabilities are implied by this tag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuardedTag {
    /// Byte offset in the HBM image, excluding the container and DCCM.
    pub offset: u32,
    pub marker: u32,
}

impl External {
    /// Use a unique, simple ASCII basename, including the `.bin` suffix.
    /// The role-specific DCCM bounds are enforced on selection.
    pub fn new(filename: &str, sha256: [u8; 32], abi: Abi) -> Result<Self> {
        let stem = filename.strip_suffix(".bin").ok_or(Error::Filename)?;
        if !(1..=60).contains(&stem.len())
            || !stem.as_bytes()[0].is_ascii_lowercase()
            || matches!(stem, "con" | "prn" | "aux" | "nul")
            || matches!(
                stem.as_bytes(),
                [b'c', b'o', b'm', b'1'..=b'9'] | [b'l', b'p', b't', b'1'..=b'9']
            )
            || !stem
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
            || Role::ALL
                .iter()
                .any(|r| filename == r.stock().0 || r.g2cf().is_some_and(|(f, _)| filename == f))
        {
            return Err(Error::Filename);
        }
        if sha256 == [0; 32] {
            return Err(Error::InvalidDigest);
        }
        Ok(Self {
            filename: filename.into(),
            sha256,
            abi,
            tag: None,
            discovery: None,
            zero_kind_arc_word: None,
        })
    }

    /// Require a legacy guarded version tag at the declared position in
    /// place of the standard discovery tag. No tag scanning or automatic
    /// fallback. The caller's ABI must have `caps == 0`. Its own host
    /// must verify the live mailbox before use.
    pub fn with_guarded_tag(mut self, tag: GuardedTag) -> Result<Self> {
        if self.abi.caps != 0 || self.tag.is_some() || self.discovery.is_some() || !tag.valid() {
            return Err(Error::InvalidTag);
        }
        self.tag = Some(tag);
        Ok(self)
    }

    /// Required for external NICs used with the stock-scheduler DAG adapter.
    /// Set the optional guarded tag first. The declaration is included in
    /// the deployment manifest. It cannot grant a write or an arbitrary read.
    pub fn with_nic_discovery(mut self, fields: NicDiscovery) -> Result<Self> {
        let first_dynamic = if self.tag.is_some() { 2 } else { 3 };
        if self.discovery.is_some()
            || !(8..=32).contains(&fields.words)
            || !(first_dynamic..fields.words).contains(&fields.heartbeat_word)
        {
            return Err(Error::InvalidDiscovery);
        }
        self.discovery = Some(fields);
        Ok(self)
    }

    /// Declare a guarded NIC that leaves the common engine type at zero.
    /// After [Self::with_guarded_tag] and [Self::with_nic_discovery], supply
    /// the zero-based index of its physical ARC ID in the private prefix.
    /// The DAG adapter requires exactly zero for this cluster and checks
    /// that ID against the SCAL binding in every private sample. There is
    /// no fallback between the two status layouts.
    pub fn with_zero_nic_kind(mut self, arc_word: u32) -> Result<Self> {
        let fields = self.discovery.ok_or(Error::InvalidDiscovery)?;
        if self.tag.is_none()
            || self.zero_kind_arc_word.is_some()
            || !(2..fields.words).contains(&arc_word)
            || arc_word == fields.heartbeat_word
        {
            return Err(Error::InvalidDiscovery);
        }
        self.zero_kind_arc_word = Some(arc_word);
        Ok(self)
    }
}

/// Pinned MME alternatives using the same filename and distinct ABIs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MmeImage {
    Compact,
    /// Compact plus G2R1 reports and retained profiles.
    Reports,
    /// Extended Compact with SRAM B and pitched views.
    SramB,
}

/// Initial selection before caller overrides. All keep vendor NICs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Base {
    #[default]
    Stock,
    /// Only the MME changes. The compute scheduler and all other workers
    /// are stock. Full SRAM and the private sync pools are enabled.
    G2cfDag(MmeImage),
    /// Qualified V5 Prefix, Compact MME, mode 5 TPC and streaming eDMA.
    /// Uses [Layout::FullSram]. Other slots keep the original binaries.
    G2cfCompute,
    /// Preview. Seven local slots including PDMA RX/TX and ROT.
    /// The complete network group stays stock.
    G2cfLocal,
    /// Preview. Also select the five collective schedulers and three
    /// guarded network eDMA workers. No distributed traffic qualification.
    G2cfStockNic,
}

/// Resource edits are independent of file selection and inherited by layers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Layout {
    /// Only change image assignments.
    #[default]
    Stock,
    /// Add the checked private SM2 pools and keep the SCAL SRAM barrier.
    PrivateSync,
    /// Also release the stock TPC SRAM reservation.
    FullSram,
}

/// Declarative per-slot choice. A new layer inherits the effective choices
/// of the previous layer, including any externally supplied pins.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum Choice {
    #[default]
    Inherit,
    Stock,
    /// Select this SDK's pinned release, including preview roles. Fails
    /// for either NIC slot. A mixed deployment needs separate testing.
    G2cf,
    /// Valid only on [Role::Mme]. Select exactly the requested pin.
    Mme(MmeImage),
    External(External),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Source {
    Stock,
    G2cf,
    External(Abi),
}

/// Resolved file requirement. Only a [Plan] guarantees all were checked.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Image {
    role: Role,
    filename: String,
    sha256: [u8; 32],
    source: Source,
    tag: Option<GuardedTag>,
    discovery: Option<NicDiscovery>,
    zero_kind_arc_word: Option<u32>,
}

impl Image {
    pub fn role(&self) -> Role {
        self.role
    }
    pub fn filename(&self) -> &str {
        &self.filename
    }
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }
    pub fn source(&self) -> Source {
        self.source
    }
    /// Present only for an explicitly requested legacy version tag.
    pub fn guarded_tag(&self) -> Option<GuardedTag> {
        self.tag
    }
    pub fn nic_discovery(&self) -> Option<NicDiscovery> {
        self.discovery
    }
    /// Private ARC ID index for an explicitly declared zero-type NIC.
    pub fn zero_kind_arc_word(&self) -> Option<u32> {
        self.zero_kind_arc_word
    }
}

#[derive(Clone, Debug)]
pub struct Overrides {
    baseline: [Choice; COUNT],
    choices: [Choice; COUNT],
    layout: Layout,
    wide_shared: bool,
    net_pools: bool,
}

impl Default for Overrides {
    fn default() -> Self {
        Self::new(Base::Stock)
    }
}

impl Overrides {
    pub fn new(base: Base) -> Self {
        let baseline = Role::ALL.map(|role| {
            if let Base::G2cfDag(mme) = base {
                return if role == Role::Mme {
                    Choice::Mme(mme)
                } else {
                    Choice::Stock
                };
            }
            let enabled = match role {
                Role::Compute | Role::Tpc | Role::Mme | Role::Edma => base != Base::Stock,
                Role::PdmaRx | Role::PdmaTx | Role::Rot => {
                    matches!(base, Base::G2cfLocal | Base::G2cfStockNic)
                }
                Role::NicScaleUp | Role::NicScaleOut => false,
                _ => base == Base::G2cfStockNic,
            };
            if enabled { Choice::G2cf } else { Choice::Stock }
        });
        let layout = match base {
            Base::Stock => Layout::Stock,
            Base::G2cfDag(_) | Base::G2cfCompute | Base::G2cfLocal | Base::G2cfStockNic => {
                Layout::FullSram
            }
        };
        Self {
            baseline,
            choices: std::array::from_fn(|_| Choice::Inherit),
            layout,
            wide_shared: false,
            net_pools: false,
        }
    }

    /// Freeze all effective choices for a new caller. Neither layer can
    /// subsequently affect the other.
    pub fn layer(&self) -> Self {
        Self {
            baseline: Role::ALL.map(|r| self.effective(r).clone()),
            choices: std::array::from_fn(|_| Choice::Inherit),
            layout: self.layout,
            wide_shared: self.wide_shared,
            net_pools: self.net_pools,
        }
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn set_layout(&mut self, layout: Layout) {
        self.layout = layout;
    }

    /// Whether the patch adds the frozen multi-card SM2 network pools
    /// (`g2cf_net_sos` `768+64`, `g2cf_net_monitors` `768+48`). Off by default
    /// so existing single-card overrides and manifests stay byte-identical.
    pub fn net_pools(&self) -> bool {
        self.net_pools
    }
    /// Opt in to adding `g2cf_net_sos` (`768..=831`) and `g2cf_net_monitors`
    /// (`768..=815`) on SM2 alongside the compute pools.
    pub fn set_net_pools(&mut self, enabled: bool) {
        self.net_pools = enabled;
    }

    /// Whether the patch raises the SCAL `hbm_shared` pool to 224 MiB.
    pub fn wide_shared(&self) -> bool {
        self.wide_shared
    }
    /// Raise the `hbm_shared` pool from 128 to 224 MiB, all that fits in its
    /// ARC window. Off by default because every session under the deployment
    /// then has 96 MiB less `global_hbm`. The patch first compares the whole
    /// list of memory pools. A DAG session can then use an arena of up to
    /// 224 MiB. The V5 adapter does not accept such a plan.
    pub fn set_wide_shared(&mut self, wide: bool) {
        self.wide_shared = wide;
    }

    fn effective(&self, role: Role) -> &Choice {
        match &self.choices[role as usize] {
            Choice::Inherit => &self.baseline[role as usize],
            value => value,
        }
    }

    pub fn image(&self, role: Role) -> Result<Image> {
        role.resolve(self.effective(role))
    }

    /// Select one role. Any validation failure leaves the layer unchanged.
    pub fn set(&mut self, role: Role, choice: Choice) -> Result<()> {
        self.set_if(&[(role, self.image(role)?.sha256(), choice)])
    }

    /// Atomically replace a set of roles if every current digest matches.
    /// The conditions refer to the selections before *any* changes. This
    /// supports paired replacements and rejects stale or duplicate edits.
    /// Verification still has to check every final file.
    pub fn set_if(&mut self, changes: &[(Role, [u8; 32], Choice)]) -> Result<()> {
        let mut next = self.clone();
        let mut seen = [false; COUNT];
        for (role, want, choice) in changes {
            if std::mem::replace(&mut seen[*role as usize], true) {
                return Err(Error::DuplicateRole(*role));
            }
            if &self.image(*role)?.sha256 != want {
                return Err(Error::Condition(*role));
            }
            next.choices[*role as usize] = choice.clone();
        }
        next.resolve()?;
        *self = next;
        Ok(())
    }

    fn resolve(&self) -> Result<Vec<Image>> {
        let mut files: Vec<Image> = Vec::with_capacity(COUNT);
        for role in Role::ALL {
            let image = self.image(role)?;
            if let Some(other) = files.iter().find(|f| f.filename == image.filename) {
                return Err(Error::DuplicateName(other.role, role));
            }
            files.push(image);
        }
        Ok(files)
    }

    /// Read and authenticate every selected image exactly once, including
    /// stock files and any currently disabled clusters. The caller supplies
    /// a bounded local reader. Nothing is installed or published.
    pub fn verify(&self, mut read: impl FnMut(Role, &str) -> io::Result<Vec<u8>>) -> Result<Plan> {
        let files = self.resolve()?;
        let mut replacements = Vec::with_capacity(COUNT);
        for f in &files {
            let bytes = read(f.role, &f.filename).map_err(|e| Error::Read(f.role, e))?;
            f.check(&bytes)?;
            replacements.push((f.source != Source::Stock).then(|| bytes.into_boxed_slice()));
        }
        Ok(Plan {
            files,
            replacements,
            layout: self.layout,
            wide_shared: self.wide_shared,
            net_pools: self.net_pools,
        })
    }

    #[cfg(test)]
    pub(crate) fn plan_for_offline_test(&self) -> Result<Plan> {
        let files = self.resolve()?;
        let replacements = vec![None; files.len()];
        Ok(Plan {
            files,
            replacements,
            layout: self.layout,
            wide_shared: self.wide_shared,
            net_pools: self.net_pools,
        })
    }
}

/// Immutable verified directory contents and matching SCAL override.
/// Stock bytes are discarded after verification. Site tooling must pin
/// their existing paths and recheck the final directory before loading.
pub struct Plan {
    files: Vec<Image>,
    replacements: Vec<Option<Box<[u8]>>>,
    layout: Layout,
    wide_shared: bool,
    net_pools: bool,
}

impl Plan {
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// See [Overrides::set_wide_shared].
    pub fn wide_shared(&self) -> bool {
        self.wide_shared
    }

    /// See [Overrides::set_net_pools].
    pub fn net_pools(&self) -> bool {
        self.net_pools
    }

    pub fn image(&self, role: Role) -> &Image {
        &self.files[role as usize]
    }

    pub fn files(&self) -> &[Image] {
        &self.files
    }

    /// Exact already-verified bytes for a replacement. `None` means that
    /// the original name should resolve to the existing stock installation.
    pub fn replacement(&self, role: Role) -> Option<&[u8]> {
        self.replacements[role as usize].as_deref()
    }
}
