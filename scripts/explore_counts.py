import requests

URL = "https://api.fda.gov/device/event.json"


def count(search, field, limit: int = 20):
    resp = requests.get(URL, params={"search": search, "count": field, "limit": limit}, timeout=30)
    resp.raise_for_status()
    return resp.json()["results"]


for term in ["laparoscope", "endoscope", "resectoscope", "hysteroscope"]:
    print(f"\n[product codes] generic_name: {term}")
    for r in count(f'device.generic_name:"{term}"', "device.device_report_product_code.exact", 8):
        print(f" {r['term']:>6}  {r['count']:>7}")

search = "device.device_report_product_code:GCJ AND date_received:[20220101 TO 20251231]"
print("\n[problem codes] GCJ, 2022-2025")
for r in count(search, "product_problems.exact", 30):
    print(f" {r['count']:>6}  {r['term']}")

print("\n[volume per year] GCJ")
for year in range(2020, 2026):
    s = f"device.device_report_product_code:GCJ AND date_received:[{year}0101 TO {year}1231]"
    resp = requests.get(URL, params={"search": s, "limit": 1}, timeout=30)
    total = resp.json()["meta"]["results"]["total"] if resp.ok else 0
    print(f" {year}: {total}")
