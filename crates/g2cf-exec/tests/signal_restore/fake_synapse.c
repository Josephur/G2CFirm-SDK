// SPDX-License-Identifier: MIT OR Apache-2.0
// Minimal empty shared library used only to verify that runtime::preflight()
// rejects a libSynapse.so mapping while still restoring process signals.

int g2cf_fake_synapse_marker(void) {
    return 1;
}
