"""python -m scripts.essayer_agent documents|sql|web "votre question" """
import sys

from src.agents import document_agent, sql_agent, web_agent
from src.evaluation.metrics import measure

AGENTS = {"documents": document_agent, "sql": sql_agent, "web": web_agent}

if len(sys.argv) < 3 or sys.argv[1] not in AGENTS:
    sys.exit(__doc__)
with measure() as metrics:
    result = AGENTS[sys.argv[1]].run(" ".join(sys.argv[2:]))
print(result["reponse"] or result["erreur"])
print("Sources :", result["sources"])
print("Trace :", result["trace"])
print("Mesures :", metrics.to_dict())
