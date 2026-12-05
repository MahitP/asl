
## Not yet reproduced on the rewritten model

- **ASL Citizen 1,000 words** (PR #5): WLASL-300 + 700 new ASL Citizen words, trained on the previous (Sign2Text-derived) architecture: 78.6% Top-1 / 93.2% Top-5 on a test set of ASL Citizen's signer-disjoint test clips plus WLASL-300's official test clips (17,201 clips). That checkpoint does not load in the rewritten `SignGCNTransformer`; retrain with `train_phase2_wlasl.py --data ml_backend/data/phase2_aslcitizen.npz --name aslcitizen` and report the signer folds before it replaces `word_gcn_best.pt`.
- **Letter palm-frame features** (PR #2): `train_phase1_letters.py --features 2`. Not trained yet; compare against `--features 1` on the same participant folds.
