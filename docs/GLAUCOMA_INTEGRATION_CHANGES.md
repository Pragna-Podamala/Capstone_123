# Optic disc/cup module: what changed in OphthaScreen

New files: `app/modules/glaucoma/{__init__,models,schemas,service,router,engine,overlay}.py`; `models/glaucoma_unet_v1/{glaucoma_seg.py,preprocess_config.json,export_manifest.json}`
(weights `localiser.pt` and `segmenter.pt` are NOT in the zip: copy them in); `scripts/{prepare_chaksu,train_glaucoma}.py`, `notebooks/train_glaucoma_kaggle.ipynb` (training provenance, unmodified, not used at runtime);
`docs/GLAUCOMA.md`; `tests/test_glaucoma_{measurement,review,reanalysis,concurrency,db_compat,regression,model_integration}.py`.

Modified (additive): `app/core/config.py` (+3 settings), `app/db_models.py` (+1 import), `app/main.py` (loader, router, schema guard, `/health` field),
`app/modules/screenings/service.py` (`Ctx.glaucoma`, `_analyze` split, re-analysis uses the general model only), `app/modules/screenings/router.py` (`_ctx` passes the engine),
`requirements.txt` (+scipy), `tests/conftest.py` (hermetic glaucoma dir, `StubGlaucoma`, `gclient`), `frontend/index.html` (+1 script/style block), `.gitignore`, `README.md`.

Not integrated: the draft's `rules_v1.json`, `assess.py`, risk tier, risk panels, risk queue/summary, and its tests.
