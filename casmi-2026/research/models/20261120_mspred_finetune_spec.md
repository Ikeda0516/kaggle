# ms-pred (708148c) fine-tuning spec for GLACIER / ICEBERG (11-20, H-ICEFT; read-only reading by a sub-agent, code never run)

- Dataset dir `data/spec_datasets/<name>/` (scripts resolve it from the repo root, common/misc_utils.py:37):
  - labels.tsv (tab): dataset, spec, ionization, formula, smiles, inchikey, instrument, collision_energies (python-list string "['30']"), precursor.
    instrument must be one of Orbitrap / QTOF / IT-FT / Unknown (chem_utils.py:277) — timsTOF rows are DROPPED silently → write QTOF
    (the v4g runner maps non-Orbitrap to QTOF too). Adduct from ion2onehot_pos; MassSpecGym is 100% [M+H]+ (other adducts untrained).
  - spec_files.hdf5: key "<spec>.ms", shape-(1,) vlen utf-8 string with SIRIUS .ms text (>parentmass, >ionization, >collision <int eV>, then "mz inten" lines);
    peaks > parentmass+1 dropped; key per CE "<spec>_collision 30".
  - splits/split.tsv: spec, Fold_0 (train/val/test; keep a few test rows).
- MAGMa (pure python + RDKit, no binaries): data_scripts/dag/run_magma.sh → magma_outputs/magma_tree.hdf5 + subformulae/no_subform.hdf5;
  GLACIER needs magma_outputs/magma_tree_with_inten.hdf5 (data_scripts/dag/add_dag_intens.py --magma-output, run_scripts/glacier/add_inten.sh).
  ICEBERG gen needs magma_tree.hdf5; inten needs predict_gen tree_preds + add_dag_intens + decoy_tree_preds (num-decoys 10).
- Decoys: pubchem_formulae_inchikey.hdf5 — one dataset per CalcMolFormula key, (1,) vlen utf-8 gzip, JSON list of [smiles_nostereo, inchikey].
  Half of all_decoy_nums from the formula list, half graph mutations. Build ours from the PubChem tier (same formula), filter leaks
  (--filter-decoys-by-retrieval-inchikey).
- Fine-tune: GLACIER --train-checkpoint (load_from_checkpoint; --learning-rate ignored → patch model.lr); restrict CUDA_VISIBLE_DEVICES to 1 GPU (DDP).
  ICEBERG gen/inten: no flag → patch load_state_dict(torch.load(pt)['state_dict']) after model build; train_contr_inten has --train-checkpoint.
- Runner checkpoints: {'hyper_parameters': plain dict, 'state_dict'} loaded with weights_only=True, Cls(**hp), strict=True; files ckpt/glacier.pt,
  gen.pt, inten.pt (gl_runner --ckpt FILE). Never change adduct/instrument tables (feature sizes fixed).
- Deps: torch 2.6 + real dgl (cu124/cu118 wheels only), torch_scatter, pygmtools, LinSATNet, einops, pytorch-lightning (2.6.6 in v4g), h5py,
  rdkit 2025.03.* (NOT 2026.03). → a separate cu124 venv for the box.
- Resources: GLACIER contrastive bs 16, CPU-bound decoy featurization (Graphormer on CPU), patience 3; ICEBERG 1 GPU + large RAM.
  MAGMa over all 2.5M spectra is too much → restrict to timsTOF (+NP-like).
