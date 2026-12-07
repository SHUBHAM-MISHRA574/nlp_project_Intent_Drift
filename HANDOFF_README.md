# What was run here (CPU sandbox, no GPU, no internet)
Full notebook pipeline executed end-to-end with the classical TF-IDF classifiers (stage.py / run_all.py).
Outputs: mse2/ (MSE2 tables+figures), ese/ (ESE tables+figures), paper/ (LaTeX tables, macros, methodology_results.tex),
webapp/model/ (deployable TF-IDF+LR model).

# Still needs a GPU (Colab) - not done here
1. In the notebook set RUN_TRANSFORMER=True (cell 36) and RUN_SWEEP=True (cell 50), run Sec. 6.2 -> 10.8.
2. Fill the TODO(GPU) lines in paper/methodology_results.tex; macros.tex refreshes automatically.
3. Plagiarism check, final submission.
