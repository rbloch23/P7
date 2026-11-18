# GAT-eksperimenter til Orienteering Problem

Alle indstillinger findes i `settings.json`. Vælg trin i `experiment.stages`:
`scenarios`, `solve`, `grasp_analysis`, `dataset`, `train`, `evaluate` og
`plot`. `all` kører standardtrinnene i rækkefølge; `grasp_analysis` køres
separat, da det kan kræve en længere GRASP-kørsel. Eksempel:

```json
"experiment": {
  "stages": ["scenarios"]
}
```

Kør fra repository-roden (`P7/`, mappen der indeholder `main/`) med
`python -m main.op_gnn.experiment_runner`. Hvis terminalen allerede står i
`main/`, gå først én mappe op med `cd ..`. Angiv en alternativ settings-fil med
`--settings sti/til/settings.json`. Samme trin kan også vælges direkte fra
kommandolinjen:

```sh
python -m main.op_gnn.experiment_runner --stage dataset
python -m main.op_gnn.experiment_runner --stage evaluate --settings sti/til/settings.json
python -m main.op_gnn.experiment_runner --stage grasp_analysis
```

Gentag `--stage` for at køre flere trin i den faste rækkefølge:
`--stage scenarios --stage solve`. Kommandolinjevalg overskriver
`experiment.stages`. Relative input- og outputstier fortolkes fra `main/`, så
scenarier, manifest, datasæt, modeller, resultater og figurer holdes i denne mappe.

Hvert trin kan startes i en separat proces. `scenarios` gemmer en
`scenario_manifest`, så senere trin bruger den samme train/test-opdeling.
`solve` gemmer valgte solverresultater per instans, efterhånden som de er løst,
og genbruger komplette resultater ved genkørsel, hvis scenariet og relevante
solverindstillinger stadig matcher. `dataset` læser disse filer, `train` læser det
gemte datasæt, `evaluate` læser model og testresultater, og `plot` læser de gemte
scenarier og løsninger. Runneren udskriver aktivt trin og fremdrift for instanser
og træningsepoker i terminalen. Kør derfor trin i denne rækkefølge:

```text
scenarios -> solve -> dataset -> train -> evaluate -> plot
```

Hvis et scenarie, en solverindstilling eller træningsudvalg ændres, genkør fra det
tidligste trin, hvis gemte artefakter skal afspejle ændringen. `plot` gør intet,
når `plotting.enabled` er `false`.

`scenario.mode` vælger generering eller indlæsning. Ved indlæsning fordeler
`scenario.split_method` enten filer fra hver sin mappe eller fra én fælles mappe.
`scenario.tmax_basis` vælger, hvad `tmax_ratios` skalerer: `"endpoint_distance"`
(standard) bruger afstanden mellem start og mål, mens `"map_size"` bruger
`scenario.map_size`. Nye scenariefilnavne indeholder basis, fx
`train_n60_basis_endpoint_distance_tmax_2_0001.txt` eller
`train_n60_basis_map_size_tmax_2_0001.txt`, så de to filtyper ikke overskriver
hinanden.
Ved generering danner den kartesiske kombination af `scenario.node_counts` og
`scenario.tmax_ratios` én instansgruppe per kombination. Med `[60, 80, 100]` og
`[2.0, 3.0]` dannes således seks grupper. `training_count` og `testing_count`
angiver antal instanser **per gruppe**. Filnavnene indeholder nodeantal og
tmax-basis/forhold.

`scenario.training_selection`, `scenario.testing_selection` og
`training_subset` understøtter `mode: "all"` eller `mode: "criteria"`.
Kriterietilstanden filtrerer på `node_counts` og `tmax_ratios`; hvis kun ét
felt har værdier, fungerer det andet som wildcard. Alle tre selectors
understøtter også `tmax_basis: "endpoint_distance"` eller `"map_size"` som
filtrering efter scenariefiltype; `null` vælger begge. `tmax_ratios` matches
mod instansens budget divideret med basis, der er gemt i filnavnet, med
tolerance for budgettets afrunding i instansfilen. Filer fra ældre datasæt uden
basis-markør bruger `scenario.tmax_basis`. `training_selection` og
`testing_selection` afgrænser scenarierne før løsningen, mens
`training_subset` afgrænser de allerede løste træningsinstanser, der bruges til
datasættet.

`solver_selection.solve.training` og `solver_selection.solve.testing` vælger
uafhængigt, hvilke løsere der køres for hvert split. Vælg `"exact"`, `"grasp"`
eller begge i listen. Dataset-, evaluerings- og plottrin kræver deres relevante
solverresultater; runneren giver en forklarende fejl, hvis en valgt solver mangler.
`solver_time_limit_seconds` sætter en valgfri vægurtidsgrænse for hver solver
under `solve` (`null` deaktiverer grænsen). En solver, der når grænsen, stoppes,
og kun dens resultat udelades; andre valgte solveres resultater for samme instans
gemmes stadig. Oversprungne resultater registreres i `skipped_solvers` og
genbruges ved genkørsel med samme indstillinger. Senere trin, der kræver et
manglende resultat, rapporterer en fejl i stedet for at behandle instansen som
komplet. Under evaluering udelades en hel instans fra sammenligning, resumé og
evalueringsmanifest, hvis en reference-solver valgt i
`solver_selection.evaluation` blev afbrudt af tidsgrænsen. De udeladte instanser
og solvernavne registreres i `comparison.json` under `skipped_instances`.
`exact_solver.subtour_constraints` vælger mellem `"mtz"` og `"lazy_sec"` for
Exact-kørsler; `"lazy_sec"` er standard og tilføjer SEC-subtour cuts via Gurobi
callback, når en incumbent indeholder en disconnected cycle.
`exact_solver.subtour_constraints` vælger mellem `"mtz"` og `"lazy_sec"` for
Exact-kørsler; `"lazy_sec"` er standard og tilføjer subtour cuts efter behov.

`solver_selection.training_source` er `exact` eller `k_best_grasp`.
`grasp.k` bestemmer antallet af GRASP-ruter, der kan blive træningsmål.
`grasp.tau` styrer, hvor kraftigt scoreforskelle påvirker rutevægtene
(standardværdi `50.0`; skal være positiv).
Kør `--stage grasp_analysis` for at sammenligne GRASP-løsningernes kvalitet
ved flere iterationsgrænser. `grasp_analysis.iterations` angiver grænserne, `grasp_analysis.k_values`
angiver løsningsrangene, og `split` vælger `training` eller `testing`.
`grasp_analysis.selection` kan begrænse dette split med `mode: "criteria"`,
`instance_ids`, `node_counts`, `tmax_ratios` og `tmax_basis`; kriterierne
kombineres. `tmax_basis: "endpoint_distance"` eller `"map_size"` vælger netop
den filtype, og `null` vælger begge.
`first_n` begrænser derefter til de første N valgte scenarier (`0` betyder alle).
Hvis `tmax_basis` ikke angives i selector, bruges basis-markøren i filnavnet;
ældre filer bruger `scenario.tmax_basis`. GRASP køres én gang per valgt instans
op til den største
iterationsgrænse; unikke ruter gemmes i deres første opdagelsesrækkefølge, så
flere grænser og k-værdier genbruger samme kørsel. Hvert punkt viser
gennemsnittet af `100 * score / reference_score` for den k'te bedste unikke
rute fundet indtil grænsen; hvis k unikke ruter endnu ikke er fundet, tæller
instansen som 0 indtil ruten findes. Reference er Exact, hvis et Exact-resultat
allerede findes; ellers bruges den bedste GRASP-score fra hele kørslen. Resultatet er
en PNG under `paths.plots/grasp_iteration_analysis/` med tilhørende data under
`paths.results/grasp_iteration_analysis/`.
GRASP-runtime i resultaterne måles nu for hele kaldet, inklusive alle
konfigurerede iterationer.
For `k_best_grasp` samles de valgte ruter i ét grafeksempel per instans.
Nodeetiketterne er en vægtet sum af rute-medlemskab: hver rutes vægt er
`exp(-(z_max - z_k) / tau)`, normaliseret så vægtene summerer til 1. Dermed
bidrager ruter med højere objective score mere, mens noder, der går igen i flere
valgte ruter, får højere etiketter. Det fjerner gentagne kopier af grafens
features og kanter og reducerer antallet af træningseksempler.
`keep_training_dataset` styrer, om JSON-datasættet bevares efter vellykket
træning (`true`, standard) eller slettes. Hvis træningen fejler, beholdes filen
til fejlsøgning eller genkørsel.
GAT-modellen bruger normaliserede koordinater, præmie (divideret med instansens
højeste node-score), start-/slutafstand, gennemsnitsafstand, rutebudget og
nodeantal (divideret med det højeste nodeantal i træningsdatasættet) som
nodefeatures. Den gemte model bruger samme nodeantalsnormalisering under
inferens. Parvise,
normaliserede afstande indgår som edge-features. Modellen har to edge-aware
attention-lag: første lag bruger fire heads, og andet lag samler til den
konfigurerede skjulte bredde. Begge lag har projekterede residualforbindelser,
og nodeklassifikatoren modtager også de oprindelige nodefeatures direkte, så
node-specifik information kan bevares gennem attention-lagene. Bredde, heads,
epoker, læringsrate, weight decay, dropout, attentionens negative hældning og
seed styres af `gat`. Træningen
reserverer `validation_fraction` af instanserne til validering (standard 0.2)
og stopper, hvis validation loss ikke forbedres med mindst `min_delta` i
`patience` epoker i træk. Modellen gemmes med vægtene fra den bedste
valideringsepoke. Alle eksempler fra samme instans holdes i samme split;
der kræves derfor mindst to træningsinstanser. `patience` er som standard 20,
og `min_delta` er som standard 0.0001.

GAT-modellen træner en nodeklassifikator og gemmes sammen med metadata.
`pruning.method` vælger mellem `"percentage"` og `"threshold"`. Den eksisterende
procentmetode (`"percentage"`) fjerner `pruning.k` procent af knuderne med
lavest forudsagt relevans; antal fjernede knuder rundes ned. `"threshold"`
fjerner knuder med forudsagt relevans under `pruning.importance_threshold`
(mellem 0 og 1). For eksempel fjerner `"method": "threshold"` og
`"importance_threshold": 0.4` noder med forudsagt sandsynlighed under 0.4.
Kilde og mål bevares altid i begge metoder.

`solver_selection.evaluation` vælger testresultaterne blandt `exact`, `grasp`
og `gat_exact`. Exact er reference for procentgabet, hvis det er valgt;
ellers bruges GRASP som reference, så evaluation kan sammenligne GRASP med
GAT+Exact uden at køre fuld Exact på hele instansen. GAT+Exact kører stadig
Exact på den prunede instans. Modellen indlæses én gang før evalueringen og
genbruges for alle instanser; GAT+Exact-runtime omfatter inferens, pruning og
Exact-søgning, men ikke modelindlæsning. Hvert resultat gemmes per instans under
`paths.results`. `comparison.json` indeholder både
`instances` med de per-instansresultater og `summary` med aggregerede mål per
metode: antal instanser, gennemsnitlig objektivscore, gennemsnitligt og
median-scoregab, gennemsnitlig og median runtime samt gennemsnitligt resterende
budget. Sammenfatningen inkluderer også speedup og score-match mod den anvendte
reference, når der findes parrede resultater. `gap_reference` angiver om
procentgabet måles mod Exact eller GRASP. Når `gat_exact` evalueres, gemmes også
`evaluation_manifest.json` med antal og ID'er for de prunede noder samt GAT's
importance-score for hver node i hver testinstans.
Plots kan slås til/fra og begrænses til valgte instansnavne eller de første N.
Når `plotting.split` er `training` eller `both`, beregnes GAT+Exact også for
træningsinstanserne, der skal tegnes.

Installér afhængighederne fra denne mappe med `pip install -r requirements.txt`.
Projektkoden kræver Python 3.9 eller nyere. Exact Solver kræver desuden en gyldig
Gurobi-installation og licens.
