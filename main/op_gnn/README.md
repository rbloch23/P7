# GAT-eksperimenter til Orienteering Problem

Alle indstillinger findes i `settings.json`. Vælg trin i `experiment.stages`:
`scenarios`, `solve`, `dataset`, `train`, `evaluate` og `plot`. `all` kører dem i
den rækkefølge. Eksempel:

```json
"experiment": {
  "stages": ["scenarios"]
}
```

Kør fra repository-roden med `python -m main.op_gnn.experiment_runner`, eller angiv
en alternativ settings-fil med `--settings sti/til/settings.json`. Samme trin kan
også vælges direkte fra kommandolinjen:

```sh
python -m main.op_gnn.experiment_runner --stage dataset
python -m main.op_gnn.experiment_runner --stage evaluate --settings sti/til/settings.json
```

Gentag `--stage` for at køre flere trin i den faste rækkefølge:
`--stage scenarios --stage solve`. Kommandolinjevalg overskriver
`experiment.stages`. Relative input- og outputstier fortolkes fra `main/`, så
scenarier, manifest, datasæt, modeller, resultater og figurer holdes i denne mappe.

Hvert trin kan startes i en separat proces. `scenarios` gemmer en
`scenario_manifest`, så senere trin bruger den samme train/test-opdeling. `solve`
gemmer Exact- og GRASP-resultater per instans. `dataset` læser disse filer, `train`
læser det gemte datasæt, `evaluate` læser model og testresultater, og `plot` læser
de gemte scenarier og løsninger. Kør derfor trin i denne rækkefølge:

```text
scenarios -> solve -> dataset -> train -> evaluate -> plot
```

Hvis et scenarie, en solverindstilling eller træningsudvalg ændres, genkør fra det
tidligste trin, hvis gemte artefakter skal afspejle ændringen. `plot` gør intet,
når `plotting.enabled` er `false`.

`scenario.mode` vælger generering eller indlæsning. Ved indlæsning fordeler
`scenario.split_method` enten filer fra hver sin mappe eller fra én fælles mappe.
Nodeantal og `tmax_ratio` anvendes ved generering; budgettet sættes af den
eksisterende generator som forholdet mellem kilde og mål. Scenarieudvalg for
træning og test styres hver for sig.

`solver_selection.training_source` er `exact` eller `k_best_grasp`.
`grasp.k` bestemmer antallet af GRASP-ruter, der kan blive træningsmål.
`training_subset` vælger alle, de første N eller navngivne træningsinstanser.
GAT-modellen træner en nodeklassifikator, gemmes sammen med metadata og fjerner
de `pruning.k` procent af alle knuder med lavest forudsagt relevans; antal
fjernede knuder rundes ned, og kilde og mål bevares altid. `pruning.k` skal være
mellem 0 og 100. GAT-modellens bredde, antal epoker, læringsrate, weight decay,
dropout, attentionens negative hældning og seed styres af `gat` i settings-filen.

`solver_selection.evaluation` vælger testresultaterne blandt `exact`, `grasp`
og `gat_exact`. Exact-resultatet er reference for procentgabet. Hvert resultat
gemmes per instans under `paths.results`, og sammenligningen skrives som JSON.
Plots kan slås til/fra og begrænses til valgte instansnavne eller de første N.
Når `plotting.split` er `training` eller `both`, beregnes GAT+Exact også for
træningsinstanserne, der skal tegnes.

Installér afhængighederne fra denne mappe med `pip install -r requirements.txt`.
Projektkoden kræver Python 3.9 eller nyere. Exact Solver kræver desuden en gyldig
Gurobi-installation og licens.
