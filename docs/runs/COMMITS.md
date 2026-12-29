# Recorded and public commit hashes

This file exists because `results.csv`, the run evidence in this folder, the hand-offs and the audit reports name commits as they were on the training machine, and those commits were rebased onto the public main branch before publishing, so their hashes differ here.

Each public commit holds the same training files, byte for byte, as the recorded one; they differ only in the files that public main already had (evaluation, video, Docker). The recorded commit of R0 to R4 is the one checked out when the row was written; R5 and the seed repeat record the commit they started under.

| Recorded (training machine) | Public commit | Runs recorded at it |
|---|---|---|
| `d060450634b0ee44e0235150f72b043c32b82c2c` | `65d7d647039d94a6078cd56b3c468e4fb4d9d69d` | R0 |
| `3d759147900cdb63e424abde26decae52780e395` | `ae54108f9936ac9f0acea8c26cb59787b8f846d7` | none |
| `581380eb19de1b36949fc2a1b415d2a50fc55ad3` | `1efd1595e9c1fad0a24c422e59358f98190d867c` | R1, R2, R3, R4 |
| `7ba59d2a3f1f43f78730ff7f691e4350c874fef1` | `ec8a5879b49d99e82f708d27afd59f38c9c1ca63` | none |
| `ecac40a8c2546bc0a38249bcce65073cc965a762` | `3ffe4caba106577604ad7ca1c94d687a08e59773` | R5 |
| `8586d3db78c5105e58ee8f2c6dd22b912f5f4321` | `323b074fde596b6a3b0e502c77cefd632ccb7a62` | none |
| `14f92ad42c27ce272cf7e407961a80a00886d734` | `e47cd84fdfda87fd51970e9e3c69832719c53aee` | R1 seed repeat |
| `a83f321397ee0e0b066192ad01d4364bad2cb7cf` | `aee1c6091a329f23f28033ae7bc4d1ed765e68ec` | none |

The mapping was checked in `docs/agent-log/T2-audit-3.md`.
