"""Optional live NWS context. It does not alter the operations-only model."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from . import config as C
from .sources import nws

PATH=C.REPORTS/'final/weather.json'

def refresh(fixture=None):
    if fixture:
        features=json.loads(Path(fixture).read_text());mode='FIXTURE'
    else:
        features=nws.fetch(sorted(C.STATE_NAMES));mode='NWS_LIVE'
    table=nws.alert_table(features)
    result={'mode':mode,'fetched_at':datetime.now(timezone.utc).isoformat(),
        'weather_changes_score':False,'states_queried':sorted(C.STATE_NAMES),
        'interpretation':'Active alerts are context, not complete forecasts. An absent alert does not establish safe weather.',
        'alerts':json.loads(table.to_json(orient='records')),'alert_count':len(table)}
    # Atomically replace only after every source request succeeds.
    PATH.parent.mkdir(parents=True,exist_ok=True)
    temp=PATH.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2));temp.replace(PATH)
    return result
