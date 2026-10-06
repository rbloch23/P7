# GAT-eksperimenter til Orienteering Problem

Alle indstillinger findes i `settings.json`. Kør hele forløbet fra repository-roden
med `python -m main.op_gnn.experiment_runner`, eller angiv en alternativ fil med
`--settings sti/til/settings.json`. Relative input- og outputstier fortolkes fra
`main/`, så scenarier, datasæt, modeller, resultater og figurer holdes i denne mappe.

`scenario.mode` vælger generering eller indlæsning. Ved indlæsning fordeler
`scenario.split_method` enten filer fra hver sin mappe eller fra én fælles mappe.
Nodeantal og `tmax_ratio` anvendes ved generering; budgettet sættes af den
eksisterende generator som forholdet mellem kilde og mål. Scenarieudvalg for
træning og test styres hver for sig.

`solver_selection.training_source` er `exact` eller `k_best_grasp`.
`grasp.k` bestemmer antallet af GRASP-ruter, der kan blive træningsmål.
`training_subset` vælger alle, de første N eller navngivne træningsinstanser.
GAT-modellen træner en nodeklassifikator, gemmes sammen med metadata og vælger
knuder over `pruning.relevance_threshold`; kilde og mål bevares altid.

`solver_selection.evaluation` vælger testresultaterne blandt `exact`, `grasp`
og `gat_exact`. Exact-resultatet er reference for procentgabet. Hvert resultat
gemmes per instans under `paths.results`, og sammenligningen skrives som JSON.
Plots kan slås til/fra og begrænses til valgte instansnavne eller de første N.
Når `plotting.split` er `training` eller `both`, beregnes GAT+Exact også for
træningsinstanserne, der skal tegnes.

Installér afhængighederne fra denne mappe med `pip install -r requirements.txt`.
Projektkoden kræver Python 3.9 eller nyere. Exact Solver kræver desuden en gyldig
Gurobi-installation og licens.
