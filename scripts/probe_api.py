import json
from pathlib import Path

import requests

URL = "https://api.fda.gov/device/event.json"
params = {"search": 'device.generic_name:"laparoscope"', "limit": 1}

resp = requests.get(URL, params=params, timeout=30)
resp.raise_for_status()
rec = resp.json()["results"][0]

out = Path("data/raw/sample_one.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rec, indent=2))

print("top-level keys:", sorted(rec.keys()))
print("event_type:", rec.get("data_recieved"))
print("product_problems:", rec.get("product_problems"))

print("\nmdr_text entries:")
for t in rec.get("mdr_text", []):
    print(f" - {t.get('text_type_code')!r}: {t.get('text', '')[:150]}...")

# device = (rec.get("device")) or [{}][0]
# print("device keys:", sorted(device.keys()))
# print('device_report_product_code:', device.get("device_report_product_code"))
# print('generic_name:', device.get("generic_name"))
# print("openfda:", device.get("openfda"))

dev = rec.get("device")
print("\ndevice type:", type(dev).__name__, "| len:", len(dev) if dev else 0)
print(json.dumps(dev, indent=2)[:1500])

count = requests.get(
    URL,
    params={"search": 'device.generic_name:"laparoscope"', "count": "event_type.exact"},
    timeout=30,
).json()
print("\nevent_type counts:", count.get("results"))
