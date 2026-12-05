"""VS Code Run: display the actual saved experiment results without reloading GPU weights."""
import json,pathlib
root=pathlib.Path(__file__).resolve().parent/'outputs/sage_ldm_pilot'
data=json.loads((root/'report.json').read_text(encoding='utf-8'))
print('Scenario Dreamer + SAGE-inspired latent knob: ACTUAL LDM sampling')
print('Generated:',data['generated_samples'],' paired scenes:',data['paired_eligible_samples'],' diffusion steps:',data['ldm_steps'])
print('Method          intensity  distance(m)  request error(m)  lane distance(m)')
for r in data['summary']:
    print(f'{r["method"]:14s} {r["intensity"]:8.2f} {r["target_center_distance_m_mean"]:12.3f} '
          f'{r["requested_position_error_m_mean"]:17.3f} {r["target_lane_point_distance_m_mean"]:17.3f}')
print('Pilot only; no closed-loop reward, no trained experts, no LMC guarantee.')
print('Full results:',root)
