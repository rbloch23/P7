"""Plain-folder result lookup and correctness checks, not live-settings checks."""
from copy import deepcopy
import json
from pathlib import Path
from orienteering.core.config import configured_path
from orienteering.core.artifacts import fingerprint
from orienteering.instances.data import validate_route, load_input


def content(instance):
    return {'vertices': [[int(n),list(map(float,instance.vertices[n]))] for n in sorted(instance.vertices)],
            'scores': [[int(n),float(instance.scores[n])] for n in sorted(instance.scores)],
            'source':int(instance.source),'sink':int(instance.sink),'budget':float(instance.budget)}


def signature(instance):
    return fingerprint(content(instance))


def validate_row(row, instance):
    """Reject changed problem data or invalid routes; ignore today's solver recipe."""
    payload=row.get('solve_parameters',{}).get('instance')
    if payload:
        from orienteering.instances.data import Instance
        historical=Instance(vertices={int(n):tuple(x) for n,x in payload['vertices']},
            scores={int(n):v for n,v in payload['scores']},source=payload['source'],sink=payload['sink'],budget=payload['budget'])
        if signature(historical)!=signature(instance):
            raise ValueError('Saved result belongs to changed instance contents: '+row['instance_id'])
    elif row.get('content_signature') != signature(instance):
        raise ValueError('Saved result lacks matching instance content metadata: '+row['instance_id'])
    methods=set(row.get('solver_outcomes',{})) | set(row.get('evaluation_outcomes',{}))
    methods |= {key for key in row if key in {'exact','grasp','gat_exact'} or key.startswith('grasp_')}
    for method in methods:
        candidates=[]
        if row.get(method):candidates.append(row[method])
        for group in ('solver_outcomes','evaluation_outcomes'):
            incumbent=row.get(group,{}).get(method,{}).get('incumbent')
            if incumbent:candidates.append(incumbent)
        for candidate in candidates:
            validate_route(instance,candidate['route'],candidate['score'])
            for route in candidate.get('best_solutions',[]):validate_route(instance,route['route'],route['score'])


def result_directory(settings, stage, split=None):
    public=settings['_public']
    options=public['solve'].get(split,{}) if stage=='solve' else public.get(stage,{})
    configured=options.get('results_directory')
    return configured_path(configured) if configured else configured_path(settings['paths']['results'])/(split or 'testing')


def find_result(directory, iid):
    matches=sorted(Path(directory).rglob(iid+'.json'))
    # Only solver/evaluation rows, never summary/sidecar files.
    matches=[p for p in matches if 'instance_id' in json.loads(p.read_text())]
    if len(matches)>1:raise ValueError('Ambiguous result filename '+iid+': '+', '.join(map(str,matches)))
    return matches[0] if matches else None


def read_selected(settings, stage, split):
    records,scenarios=load_input(settings,'evaluate' if stage=='evaluation' else ('plot' if stage=='plotting' else stage),split)
    if not scenarios:raise ValueError('No instances selected for '+stage)
    if len({r['instance_id'] for r in records})!=len(records):raise ValueError('Selected filenames must have unique stems.')
    directory=result_directory(settings,stage,split)
    rows=[]
    for iid,instance in scenarios:
        path=find_result(directory,iid)
        if path is None:raise ValueError('Missing saved result for '+iid+' in '+str(directory))
        row=json.loads(path.read_text());validate_row(row,instance)
        row=deepcopy(row);row['instance_id']=iid
        row['_source_result_file']=str(path)
        rows.append(row)
    return records,scenarios,rows
