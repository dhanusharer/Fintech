"""
scripts/extract_pilot_data.py
Extract real API responses for the three pilot accounts:
- ACCT_156301 (Burst activity)
- ACCT_006862 (Commercial relationships)
- ACCT_073424 (Unresolved endpoints)
"""
import urllib.request
import json
from pathlib import Path

def get(url):
    return json.loads(urllib.request.urlopen(url).read().decode('utf-8'))

accounts = ['ACCT_156301', 'ACCT_006862', 'ACCT_073424']
full_pilot_data = {}

for acc in accounts:
    base = f'http://127.0.0.1:8000/api/v1/accounts/{acc}'
    profile = get(base)
    risk = get(f'{base}/risk')
    manifest = get(f'{base}/evidence-manifest')
    obs = get(f'{base}/observability')
    actions = get(f'{base}/verification-actions')
    sens = get(f'{base}/sensitivity-runs')
    replay = get(f'{base}/replay-manifest')
    timeline = get(f'{base}/timeline')
    network = get(f'{base}/network')

    full_pilot_data[acc] = {
        'profile': {
            'account_id': profile.get('account_id'),
            'status': profile.get('account_status'),
            'scheme': profile.get('scheme_code'),
            'product_family': profile.get('product_family'),
            'opening_date': profile.get('account_opening_date'),
            'avg_balance': profile.get('avg_balance'),
            'customer_age': profile.get('customer', {}).get('customer_age'),
            'masked_name': profile.get('customer', {}).get('masked_name'),
            'masked_phone': profile.get('customer', {}).get('masked_phone'),
            'branch_code': profile.get('branch', {}).get('branch_code'),
            'branch_city': profile.get('branch', {}).get('branch_city'),
        },
        'risk': {
            'score': risk.get('model_score'),
            'tier': risk.get('risk_tier'),
            'top_factors': risk.get('top_factors', [])[:4],
        },
        'manifest': {
            'total': manifest.get('total_assertions'),
            'facts': manifest.get('observed_facts_count'),
            'derived': manifest.get('derived_indicators_count'),
            'inferences': manifest.get('model_inferences_count'),
            'gaps': manifest.get('data_gaps_count'),
            'unknowns': manifest.get('unknowns_count'),
            'sample_assertions': [
                {
                    'id': a.get('assertion_id'),
                    'type': a.get('assertion_type'),
                    'title': a.get('title'),
                    'status': a.get('identity_resolution_status')
                }
                for a in manifest.get('assertions', [])[:5]
            ]
        },
        'observability': {
            'match_rate': obs.get('counterparty_resolution', {}).get('account_formatted_match_rate'),
            'internal_rate': obs.get('counterparty_resolution', {}).get('internal_system_match_rate'),
            'external_rate': obs.get('counterparty_resolution', {}).get('external_counterparty_rate'),
            'unresolved_rate': obs.get('counterparty_resolution', {}).get('unresolved_endpoint_rate'),
            'total_counterparties': obs.get('counterparty_resolution', {}).get('total_counterparties_seen'),
            'field_coverage': obs.get('field_coverage', {}).get('overall_field_completeness_rate'),
            'days_spanned': obs.get('temporal_coverage', {}).get('days_spanned'),
        },
        'actions': [
            {
                'type': a.get('action_type'),
                'priority': a.get('priority'),
                'title': a.get('title'),
                'rationale': a.get('regulatory_or_investigative_rationale')
            }
            for a in actions.get('actions', [])
        ],
        'sensitivity': {
            'baseline': sens.get('baseline_risk_score'),
            'robustness': sens.get('overall_robustness'),
            'top_k_stability': sens.get('top_k_stability_score'),
            'scenarios': [
                {
                    'name': s.get('scenario_name'),
                    'score': s.get('perturbed_score'),
                    'delta': s.get('score_delta')
                }
                for s in sens.get('scenarios', [])
            ]
        },
        'replay': {
            'assessment_id': replay.get('assessment_id'),
            'input_hash': replay.get('canonical_input_hash'),
            'output_hash': replay.get('canonical_output_hash'),
            'model_sha256': replay.get('model_artifact_sha256'),
            'determinism_verified': replay.get('determinism_verified'),
        },
        'timeline': {
            'total_buckets': timeline.get('total_buckets'),
            'candidate_window': timeline.get('candidate_window'),
        },
        'network': {
            'nodes': network.get('node_count'),
            'edges': network.get('edge_count'),
        }
    }

output_path = Path("scratch_pilot_data.json")
with open(output_path, "w") as f:
    json.dump(full_pilot_data, f, indent=2)

print("Saved scratch_pilot_data.json successfully!")
for acc, d in full_pilot_data.items():
    print(f"=== {acc} ===")
    print(f"Risk: {d['risk']['score']} ({d['risk']['tier']}) | Nodes: {d['network']['nodes']} | Edges: {d['network']['edges']}")
    print(f"Obs Match: {d['observability']['match_rate']}% | External: {d['observability']['external_rate']}% | Unresolved: {d['observability']['unresolved_rate']}%")
    print(f"Actions ({len(d['actions'])}): {[a['type'] for a in d['actions']]}")
