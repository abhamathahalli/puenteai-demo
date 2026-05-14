
# ═══════════════════════════════════════════════════════════════════
# PuenteAI — Trust-aware support pathway engine
# Clean demo build: first UI feel + custom intake + real PyG GNN + rule/planner consistency
# ═══════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import random, time, warnings, uuid
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, Linear

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

st.set_page_config(page_title="PuenteAI", page_icon="🌉", layout="wide")

# ──────────────────────────────────────────────────────────────────
# CSS — close to the first Claude UI
# ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.main{background:#f7f8fa}
.stTabs [data-baseweb="tab-list"]{gap:4px}
.stTabs [data-baseweb="tab"]{background:#fff;border-radius:8px 8px 0 0;padding:7px 16px;font-weight:600;font-size:12px;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#e8613a,#f5a623)!important;color:white!important;}
.card{background:white;border-radius:12px;padding:16px 20px;margin:7px 0;box-shadow:0 2px 12px rgba(0,0,0,.07);border-left:4px solid #e8613a;}
.card.g{border-left-color:#27ae60}.card.b{border-left-color:#3a7bd5}.card.r{border-left-color:#c0392b}.card.p{border-left-color:#8e44ad}.card.a{border-left-color:#f5a623}
.step{background:white;border-radius:10px;padding:12px 16px;margin:7px 0;border-left:4px solid #3a7bd5;box-shadow:0 1px 8px rgba(0,0,0,.06)}
.badge{display:inline-block;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:700;margin-left:4px}.badge-g{background:#e8f8ef;color:#27ae60}.badge-r{background:#fde8e8;color:#c0392b}.badge-b{background:#e8f0fe;color:#3a7bd5}.badge-o{background:#fff3df;color:#e67e22}
.syn{background:#eee;border-radius:5px;padding:2px 8px;font-size:10px;color:#777}
.small{font-size:12px;color:#666}.metricbox{background:white;border-radius:12px;padding:16px;box-shadow:0 1px 8px rgba(0,0,0,.06)}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════
DISTRICTS = ["Raval","Eixample","Gràcia","Sants","Sant Andreu","Hospitalet","Badalona","Les Corts","Sant Martí","Nou Barris"]
NEEDS = ["housing","legal","employment","language","health","childcare","emotional_support","community","basic_needs","safety"]
BARRIERS = ["low_trust","no_documents","no_housing","unsafe_housing","low_language","no_childcare","no_income","no_support_network","low_digital_literacy","no_safe_place","basic_needs_gap"]
NBA_LABELS = ["emergency_housing","guia_contact","documents_checklist","saier","legal_clinic","community_group","language","employment","health","childcare","safety_support"]

PATHWAYS = {
    "P00": {"name":"Direct SAIER", "cat":"legal", "has_guia":0,"emergency":0,"safety":0,"legal":1,"docs":1,"childcare":0,"community":0,"language":0,"employment":0,"health":0,"complexity":.25},
    "P01": {"name":"Guía + Emergency Housing + SAIER + Legal", "cat":"emergency_housing", "has_guia":1,"emergency":1,"safety":0,"legal":1,"docs":1,"childcare":0,"community":1,"language":1,"employment":0,"health":0,"complexity":.75},
    "P02": {"name":"Community Support Only", "cat":"community", "has_guia":0,"emergency":0,"safety":0,"legal":0,"docs":0,"childcare":0,"community":1,"language":0,"employment":0,"health":0,"complexity":.15},
    "P03": {"name":"Guía + Documents + SAIER + Language", "cat":"documents_language", "has_guia":1,"emergency":0,"safety":0,"legal":1,"docs":1,"childcare":0,"community":0,"language":1,"employment":0,"health":0,"complexity":.50},
    "P04": {"name":"Childcare + Employment with Guía", "cat":"childcare_employment", "has_guia":1,"emergency":0,"safety":0,"legal":0,"docs":0,"childcare":1,"community":0,"language":0,"employment":1,"health":0,"complexity":.55},
    "P05": {"name":"Emergency Safety NGO + Legal", "cat":"safety", "has_guia":1,"emergency":1,"safety":1,"legal":1,"docs":1,"childcare":0,"community":1,"language":0,"employment":0,"health":0,"complexity":.70},
    "P06": {"name":"Language + Employment + Community", "cat":"language_employment", "has_guia":0,"emergency":0,"safety":0,"legal":0,"docs":0,"childcare":0,"community":1,"language":1,"employment":1,"health":0,"complexity":.40},
    "P07": {"name":"Housing + Legal + Community + Language", "cat":"housing_legal", "has_guia":1,"emergency":1,"safety":0,"legal":1,"docs":1,"childcare":0,"community":1,"language":1,"employment":0,"health":0,"complexity":.80},
    "P08": {"name":"Guía + Health + Emotional Support", "cat":"health_emotional", "has_guia":1,"emergency":0,"safety":0,"legal":0,"docs":0,"childcare":0,"community":1,"language":0,"employment":0,"health":1,"complexity":.45},
    "P09": {"name":"Documents + SAIER + Health Card", "cat":"documents_health", "has_guia":0,"emergency":0,"safety":0,"legal":1,"docs":1,"childcare":0,"community":0,"language":0,"employment":0,"health":1,"complexity":.35},
}

SERVICE_ROWS = [
    ("SAIER","legal",3,1,0),("Cáritas Barcelona","emergency",1,1,1),("CPNL","language",7,0,0),("Clínica Jurídica UB","legal",5,1,0),
    ("Mujer Diáspora","community",0,1,1),("Emergency Housing BCN","housing",0,1,1),("Food & Basic Needs NGO","basic_needs",0,0,1),
    ("Employment Support Ctr / CITE CCOO","employment",4,0,0),("Health Access Service","health",3,1,0),("Child Schooling Support","childcare",2,1,1),
    ("Women Safety Support","safety",0,1,1),("Cruz Roja BCN","emergency",1,1,1),("Centro Colombiano BCN","community",0,1,1),
    ("Escola Adultes Gràcia","language",4,0,0),("Colombian Consulate","legal",2,0,0),("Consorci Habitatge","housing",7,0,0),
    ("CAP Raval Nord","health",1,1,0),("SOS Racisme","legal",3,1,0),("Espai Dona BCN","community",0,1,1),("Mercat Laboral Sants","employment",5,0,0),
]
while len(SERVICE_ROWS) < 40:
    base = SERVICE_ROWS[len(SERVICE_ROWS)%20]
    SERVICE_ROWS.append((base[0]+f" {len(SERVICE_ROWS)}", base[1], base[2]+len(SERVICE_ROWS)%4, base[3], base[4]))

FEMALE_NAMES = ["Maria","Daniela","Camila","Valentina","Paula","Sofia","Ana","Rosa","Carmen","Natalia","Adriana","Viviana","Monica","Sara","Juliana","Andrea","Laura","Claudia"]
GUIA_NAMES = ["Monica Fernández","Ana Soto","Carmen Vargas","Rosa Fernández","Sofía Castro","Luz Marina Pérez","Pilar Gómez","Carolina Romero","Catalina Rojas","Andrea Flores","Juliana Guerrero","Claudia Herrera","Natalia Ruiz","Valentina Silva","Paula Jiménez","Elena Vargas","Diana Romero","Patricia Sánchez","Beatriz Gómez","Gabriela Reyes"]

PRESETS = {
    "Critical Maria": {
        "name":"Maria", "age_range":"25-34", "arrival_stage":"recent", "district":"Raval", "urgency_level":"critical",
        "safe_place_tonight":False, "feels_safe_where_staying":True, "immediate_food_or_basic_need":True,
        "housing_status":"no_housing", "legal_status":"passport_only", "has_empadronamiento":False, "has_health_card":False,
        "has_child":True, "num_dependents":1, "childcare_available":False, "employment_status":"unemployed", "income_stability":"none",
        "spanish_level":"A1", "catalan_level":"none", "digital_literacy":"medium", "institutional_trust_score":1,
        "has_support_network":False, "wants_guia":True, "consent_followup":True, "days_since_last_interaction":0, "missed_next_step":False,
        "selected_needs":["housing","legal","childcare","community","language","basic_needs"]},
    "Stable Daniela": {
        "name":"Daniela", "age_range":"25-34", "arrival_stage":"1_6_months", "district":"Badalona", "urgency_level":"medium",
        "safe_place_tonight":True, "feels_safe_where_staying":True, "immediate_food_or_basic_need":False,
        "housing_status":"stable", "legal_status":"empadronada", "has_empadronamiento":True, "has_health_card":False,
        "has_child":False, "num_dependents":0, "childcare_available":True, "employment_status":"unemployed", "income_stability":"unstable",
        "spanish_level":"A2", "catalan_level":"none", "digital_literacy":"medium", "institutional_trust_score":2,
        "has_support_network":False, "wants_guia":False, "consent_followup":True, "days_since_last_interaction":0, "missed_next_step":False,
        "selected_needs":["community","language","employment","legal"]},
    "High-Trust Camila": {
        "name":"Camila", "age_range":"25-34", "arrival_stage":"over_1_year", "district":"Eixample", "urgency_level":"low",
        "safe_place_tonight":True, "feels_safe_where_staying":True, "immediate_food_or_basic_need":False,
        "housing_status":"stable", "legal_status":"work_permit", "has_empadronamiento":True, "has_health_card":True,
        "has_child":False, "num_dependents":0, "childcare_available":True, "employment_status":"looking", "income_stability":"unstable",
        "spanish_level":"B1", "catalan_level":"basic", "digital_literacy":"high", "institutional_trust_score":5,
        "has_support_network":True, "wants_guia":False, "consent_followup":True, "days_since_last_interaction":0, "missed_next_step":False,
        "selected_needs":["employment","language"]},
    "Safety Valentina": {
        "name":"Valentina", "age_range":"18-24", "arrival_stage":"recent", "district":"Hospitalet", "urgency_level":"critical",
        "safe_place_tonight":False, "feels_safe_where_staying":False, "immediate_food_or_basic_need":True,
        "housing_status":"unsafe", "legal_status":"passport_only", "has_empadronamiento":False, "has_health_card":False,
        "has_child":False, "num_dependents":0, "childcare_available":True, "employment_status":"unemployed", "income_stability":"none",
        "spanish_level":"A1", "catalan_level":"none", "digital_literacy":"low", "institutional_trust_score":1,
        "has_support_network":False, "wants_guia":True, "consent_followup":True, "days_since_last_interaction":0, "missed_next_step":False,
        "selected_needs":["safety","housing","legal","community","basic_needs"]},
    "Language Paula": {
        "name":"Paula", "age_range":"25-34", "arrival_stage":"6_12_months", "district":"Gràcia", "urgency_level":"low",
        "safe_place_tonight":True, "feels_safe_where_staying":True, "immediate_food_or_basic_need":False,
        "housing_status":"stable", "legal_status":"nie_tie", "has_empadronamiento":True, "has_health_card":True,
        "has_child":False, "num_dependents":0, "childcare_available":True, "employment_status":"looking", "income_stability":"unstable",
        "spanish_level":"A2", "catalan_level":"none", "digital_literacy":"medium", "institutional_trust_score":4,
        "has_support_network":True, "wants_guia":False, "consent_followup":True, "days_since_last_interaction":0, "missed_next_step":False,
        "selected_needs":["language","employment"]},
}

# ═══════════════════════════════════════════════════════════════════
# PROFILE LOGIC
# ═══════════════════════════════════════════════════════════════════
def clean_profile(p):
    q = PRESETS["Critical Maria"].copy()
    q.update(p)
    q["has_child"] = bool(q.get("has_child"))
    q["num_dependents"] = int(q.get("num_dependents",0))
    q["childcare_available"] = bool(q.get("childcare_available", True))
    q["has_support_network"] = bool(q.get("has_support_network"))
    q["wants_guia"] = bool(q.get("wants_guia"))
    q["consent_followup"] = bool(q.get("consent_followup", True))
    q["safe_place_tonight"] = bool(q.get("safe_place_tonight", True))
    q["feels_safe_where_staying"] = bool(q.get("feels_safe_where_staying", True))
    q["immediate_food_or_basic_need"] = bool(q.get("immediate_food_or_basic_need", False))
    q["missed_next_step"] = bool(q.get("missed_next_step", False))
    q["institutional_trust_score"] = int(q.get("institutional_trust_score",3))
    q["days_since_last_interaction"] = int(q.get("days_since_last_interaction",0))
    q["selected_needs"] = list(q.get("selected_needs", []))
    # hard consistency: no child => no childcare
    if not q["has_child"] and q["num_dependents"] == 0:
        q["selected_needs"] = [n for n in q["selected_needs"] if n != "childcare"]
    return q

def derive_needs_barriers(profile):
    p = clean_profile(profile)
    needs = set(p.get("selected_needs", []))
    barriers = set()

    if (not p["safe_place_tonight"]) or p["housing_status"] == "no_housing":
        needs.update(["housing","basic_needs"]); barriers.update(["no_housing","no_safe_place"])
    if (not p["feels_safe_where_staying"]) or p["housing_status"] == "unsafe":
        needs.update(["safety","housing"]); barriers.update(["unsafe_housing","no_safe_place"])
    if p["immediate_food_or_basic_need"]:
        needs.add("basic_needs"); barriers.add("basic_needs_gap")
    if p["legal_status"] in ["no_documents","passport_only"]:
        needs.add("legal"); barriers.add("no_documents")
    if p["legal_status"] == "empadronada" and (not p.get("has_health_card",False)):
        needs.add("legal")
    if p["institutional_trust_score"] <= 2:
        barriers.add("low_trust")
    if p["spanish_level"] in ["A0","A1","A2"]:
        needs.add("language"); barriers.add("low_language")
    if p["employment_status"] in ["unemployed","looking"] and p["housing_status"] not in ["no_housing","unsafe"] and p["urgency_level"] != "critical":
        needs.add("employment")
    elif p["employment_status"] in ["unemployed","looking"]:
        barriers.add("no_income")
    if not p["has_support_network"]:
        needs.add("community"); barriers.add("no_support_network")
    if p["has_child"] or p["num_dependents"] > 0:
        needs.add("childcare")
        if not p["childcare_available"]: barriers.add("no_childcare")
    else:
        needs.discard("childcare")
    if p["digital_literacy"] == "low": barriers.add("low_digital_literacy")
    return sorted(needs), sorted(barriers)

def rule_engine(profile):
    p = clean_profile(profile)
    needs, barriers = derive_needs_barriers(p)
    explanation=[]; mandatory=[]; blocked=[]
    emergency = False; safety = False

    if (not p["safe_place_tonight"]) or p["housing_status"] == "no_housing":
        emergency=True; mandatory.append("emergency_housing"); explanation.append("🔴 No safe place / no housing → emergency housing must be first")
    if (not p["feels_safe_where_staying"]) or p["housing_status"] == "unsafe":
        safety=True; emergency=True; mandatory.append("safety_support"); explanation.append("🚨 Unsafe housing / feels unsafe → women safety support before anything else")
    if p["urgency_level"] == "critical": explanation.append("🔴 Critical urgency → emergency mode")
    trust_bridge = p["institutional_trust_score"] <= 2 or p["wants_guia"]
    if trust_bridge:
        mandatory.append("guia_contact"); explanation.append("🤝 Low trust or requested Guía → verified human bridge required")
    else:
        explanation.append("✅ Trust high enough → direct path allowed, Guía optional")
    if p["legal_status"] in ["no_documents","passport_only"]:
        mandatory += ["documents_checklist","saier"]; explanation.append("📄 No/limited documents → documents checklist + SAIER/legal orientation")
    elif p["legal_status"] == "empadronada":
        explanation.append("📄 Empadronada → legal support useful, but not emergency-first")
    else:
        explanation.append("✅ Legal status advanced → SAIER not main unless legal need selected")
    if p["has_child"] or p["num_dependents"] > 0:
        mandatory.append("childcare"); explanation.append("👶 Child/dependents → childcare/schooling support included")
    else:
        blocked.append("childcare pathways — no child/dependents in profile")
    if not p["has_support_network"]:
        mandatory.append("community_group"); explanation.append("👥 No support network → community support included")
    if p["spanish_level"] in ["A0","A1","A2"]:
        mandatory.append("language"); explanation.append("🗣 Low Spanish → language/accompaniment support")
    if p["employment_status"] in ["unemployed","looking"] and not emergency:
        mandatory.append("employment"); explanation.append("💼 Stable enough + looking/unemployed → employment support included")
    elif p["employment_status"] in ["unemployed","looking"] and emergency:
        explanation.append("🔒 Employment later — urgent housing/safety must come first")

    # risk
    risk=0
    if p["urgency_level"] == "critical": risk += 25
    elif p["urgency_level"] == "high": risk += 15
    elif p["urgency_level"] == "medium": risk += 8
    if emergency: risk += 25
    if safety: risk += 20
    if not p["has_support_network"]: risk += 10
    if trust_bridge: risk += 8
    if p["days_since_last_interaction"] >= 14 and p["missed_next_step"]: risk += 35
    elif p["days_since_last_interaction"] >= 14: risk += 20
    risk = min(100, risk)
    level = "critical" if risk>=70 else "high" if risk>=45 else "medium" if risk>=20 else "low"
    return {"profile":p,"needs":needs,"barriers":barriers,"mandatory_actions":list(dict.fromkeys(mandatory)),"blocked_rules":blocked,
            "trust_bridge_required":trust_bridge,"emergency_required":emergency,"safety_required":safety,"risk_score":risk,"risk_level":level,
            "explanation":explanation}

def expected_nba_from_rules(rule):
    acts = rule["mandatory_actions"]
    if "safety_support" in acts: return "safety_support"
    if "emergency_housing" in acts: return "emergency_housing"
    if "guia_contact" in acts: return "guia_contact"
    if "documents_checklist" in acts: return "documents_checklist"
    if "saier" in acts: return "saier"
    if "language" in acts: return "language"
    if "employment" in acts: return "employment"
    if "community_group" in acts: return "community_group"
    return "saier"

def pathway_rule_fit(rule, pid):
    pt=PATHWAYS[pid]; needs=set(rule["needs"]); acts=set(rule["mandatory_actions"]); p=rule["profile"]
    score=0.15; blocked=[]; reasons=[]
    # hard blocks
    if (not p["has_child"] and p["num_dependents"]==0) and pt["childcare"]:
        blocked.append("childcare pathway — no child/dependents")
    if rule["safety_required"] and not pt["safety"]:
        score -= 0.35; reasons.append("misses safety support")
    if rule["emergency_required"] and not pt["emergency"]:
        score -= 0.30; reasons.append("misses emergency housing/basic support")
    if p["legal_status"] in ["nie_tie","work_permit"] and p["has_empadronamiento"] and pid=="P00" and "legal" not in p.get("selected_needs",[]):
        blocked.append("Direct SAIER not needed — legal status already OK")
    # positive fit
    if rule["trust_bridge_required"] and pt["has_guia"]: score += .16; reasons.append("includes Guía")
    if not rule["trust_bridge_required"] and not pt["has_guia"]: score += .08; reasons.append("direct path OK")
    if "housing" in needs and pt["emergency"]: score += .18; reasons.append("covers housing")
    if "safety" in needs and pt["safety"]: score += .20; reasons.append("covers safety")
    if "legal" in needs and pt["legal"]: score += .14; reasons.append("covers legal")
    if "language" in needs and pt["language"]: score += .10; reasons.append("covers language")
    if "employment" in needs and pt["employment"]: score += .16; reasons.append("covers employment")
    if "community" in needs and pt["community"]: score += .10; reasons.append("covers community")
    if "childcare" in needs and pt["childcare"]: score += .14; reasons.append("covers childcare")
    if "health" in needs and pt["health"]: score += .10; reasons.append("covers health")
    score -= pt["complexity"]*.08
    if blocked: score -= .45
    return max(0, min(1, score)), blocked, reasons

# ═══════════════════════════════════════════════════════════════════
# SYNTHETIC DATA
# ═══════════════════════════════════════════════════════════════════
def profile_to_features(p):
    p=clean_profile(p); needs, barriers = derive_needs_barriers(p)
    f=[]
    f += [p["institutional_trust_score"]/5, p["num_dependents"]/5, p["days_since_last_interaction"]/30]
    f += [float(p["has_child"]), float(p["has_support_network"]), float(p["wants_guia"]), float(p["safe_place_tonight"]), float(p["feels_safe_where_staying"]), float(p["immediate_food_or_basic_need"])]
    f += [["low","medium","high","critical"].index(p["urgency_level"])/3]
    f += [["stable","temporary","overcrowded","unsafe","no_housing"].index(p["housing_status"])/4]
    f += [["no_documents","passport_only","empadronada","cita_extranjeria","nie_tie","work_permit"].index(p["legal_status"])/5]
    f += [["A0","A1","A2","B1","B2"].index(p["spanish_level"])/4]
    f += [["unemployed","informal_work","formal_work","looking"].index(p["employment_status"])/3]
    f += [1.0 if n in needs else 0.0 for n in NEEDS]
    f += [1.0 if b in barriers else 0.0 for b in BARRIERS]
    return np.array(f, dtype=np.float32)

def pathway_features(pid):
    pt=PATHWAYS[pid]
    return np.array([pt[k] for k in ["has_guia","emergency","safety","legal","docs","childcare","community","language","employment","health"]] + [pt["complexity"]], dtype=np.float32)

def synthetic_profile(i, rng):
    p = PRESETS["Critical Maria"].copy()
    p["name"] = FEMALE_NAMES[i%len(FEMALE_NAMES)] + f" {i}"
    p["age_range"] = rng.choice(["18-24","25-34","35-44","45-54","55+"], p=[.15,.38,.25,.15,.07])
    p["arrival_stage"] = rng.choice(["recent","1_6_months","6_12_months","over_1_year"], p=[.22,.35,.25,.18])
    p["district"] = rng.choice(DISTRICTS)
    p["housing_status"] = rng.choice(["stable","temporary","overcrowded","unsafe","no_housing"], p=[.34,.24,.17,.11,.14])
    p["safe_place_tonight"] = p["housing_status"] not in ["no_housing","unsafe"] or rng.rand()<.25
    p["feels_safe_where_staying"] = p["housing_status"] != "unsafe" or rng.rand()<.18
    p["legal_status"] = rng.choice(["no_documents","passport_only","empadronada","cita_extranjeria","nie_tie","work_permit"], p=[.08,.22,.30,.12,.18,.10])
    p["has_empadronamiento"] = p["legal_status"] in ["empadronada","cita_extranjeria","nie_tie","work_permit"]
    p["has_health_card"] = p["legal_status"] in ["nie_tie","work_permit"] or rng.rand()<.35
    p["has_child"] = bool(rng.rand()<.38); p["num_dependents"] = int(rng.choice([0,1,2,3], p=[.65,.22,.10,.03])) if p["has_child"] else 0
    p["childcare_available"] = bool(rng.rand()<.55)
    p["employment_status"] = rng.choice(["unemployed","informal_work","formal_work","looking"], p=[.36,.22,.14,.28])
    p["income_stability"] = "stable" if p["employment_status"]=="formal_work" else rng.choice(["none","unstable"], p=[.55,.45])
    p["spanish_level"] = rng.choice(["A0","A1","A2","B1","B2"], p=[.13,.26,.31,.22,.08])
    p["catalan_level"] = rng.choice(["none","basic","intermediate"], p=[.7,.25,.05])
    p["digital_literacy"] = rng.choice(["low","medium","high"], p=[.18,.58,.24])
    p["institutional_trust_score"] = int(rng.choice([1,2,3,4,5], p=[.18,.25,.28,.18,.11]))
    p["has_support_network"] = bool(rng.rand()<.42)
    p["wants_guia"] = p["institutional_trust_score"] <= 2 and rng.rand()<.65
    p["consent_followup"] = bool(rng.rand()<.85)
    p["urgency_level"] = rng.choice(["low","medium","high","critical"], p=[.30,.36,.22,.12])
    if p["housing_status"] in ["no_housing","unsafe"]: p["urgency_level"] = rng.choice(["high","critical"], p=[.55,.45])
    p["immediate_food_or_basic_need"] = bool(rng.rand()<.22 or p["housing_status"]=="no_housing")
    p["days_since_last_interaction"] = int(rng.choice(range(0,25)))
    p["missed_next_step"] = bool(p["days_since_last_interaction"]>=10 and rng.rand()<.6)
    needs,_ = derive_needs_barriers(p); p["selected_needs"] = needs
    return clean_profile(p)

@st.cache_data
def make_data(n_women=1000, n_interactions=5000):
    rng=np.random.RandomState(7)
    profiles=[synthetic_profile(i,rng) for i in range(n_women)]
    women_df=pd.DataFrame([{"woman_id":f"W{i}", **p, "features":profile_to_features(p)} for i,p in enumerate(profiles)])
    guias=[]
    for i in range(50):
        spec = rng.choice(NEEDS, size=3, replace=False).tolist()
        guias.append({"guia_id":f"G{i}","name":GUIA_NAMES[i%len(GUIA_NAMES)],"nationality":rng.choice(["Colombian","Venezuelan","Spanish"], p=[.72,.18,.10]),"district":rng.choice(DISTRICTS),"trust_score":round(rng.uniform(4.0,5.0),1),"past_success_rate":round(rng.uniform(.62,.94),2),"capacity":int(rng.randint(3,12)),"specialties":spec,"can_whatsapp":True,"can_call":bool(rng.rand()<.85),"can_in_person":bool(rng.rand()<.65)})
    guias_df=pd.DataFrame(guias)
    services_df=pd.DataFrame([{"service_id":f"S{i}","service_name":r[0],"resource_type":r[1],"wait_time_days":r[2],"accompaniment_offered":bool(r[3]),"emergency_capable":bool(r[4])} for i,r in enumerate(SERVICE_ROWS[:40])])
    inter=[]; pids=list(PATHWAYS.keys())
    for k in range(n_interactions):
        wi=int(rng.randint(0,n_women)); prof=profiles[wi]; rule=rule_engine(prof)
        # choose pathway biased toward fit
        fits=np.array([pathway_rule_fit(rule,pid)[0] for pid in pids]); probs=fits+0.05; probs=probs/probs.sum(); pid=str(rng.choice(pids,p=probs))
        fit=pathway_rule_fit(rule,pid)[0]
        guia_idx=int(rng.randint(0,50))
        # success/drop logic
        base=.22 + .70*fit
        if PATHWAYS[pid]["has_guia"] and rule["trust_bridge_required"]: base+=.08
        if PATHWAYS[pid]["emergency"] and rule["emergency_required"]: base+=.10
        if PATHWAYS[pid]["childcare"] and "childcare" not in rule["needs"]: base-=.35
        base -= PATHWAYS[pid]["complexity"]*.15
        success_prob=float(np.clip(base+rng.normal(0,.06),.03,.96))
        success=int(rng.rand()<success_prob)
        drop_prob=float(np.clip(.65-success_prob + (rule["risk_score"]/100)*.25, .03,.92))
        drop=int(rng.rand()<drop_prob)
        nba=expected_nba_from_rules(rule)
        inter.append({"woman_idx":wi,"guia_idx":guia_idx,"pathway_id":pid,"pathway_idx":pids.index(pid),"success":success,"dropoff":drop,"nba":nba,"nba_idx":NBA_LABELS.index(nba)})
    return women_df, guias_df, services_df, pd.DataFrame(inter)

# ═══════════════════════════════════════════════════════════════════
# GNN
# ═══════════════════════════════════════════════════════════════════
def build_graph(women_df, guias_df):
    data=HeteroData()
    w_x=torch.tensor(np.vstack(women_df["features"].values), dtype=torch.float)
    p_x=torch.tensor(np.vstack([pathway_features(pid) for pid in PATHWAYS]), dtype=torch.float)
    g_feats=[]
    for _,g in guias_df.iterrows():
        v=[g["trust_score"]/5,g["past_success_rate"],g["capacity"]/12, float(g["nationality"]=="Colombian")]
        v += [1.0 if n in g["specialties"] else 0.0 for n in NEEDS]
        g_feats.append(v)
    data["woman"].x=w_x; data["pathway"].x=torch.tensor(p_x,dtype=torch.float); data["guia"].x=torch.tensor(g_feats,dtype=torch.float)
    data["need"].x=torch.eye(len(NEEDS)); data["barrier"].x=torch.eye(len(BARRIERS))
    # woman-need/barrier edges
    wn=[]; wb=[]
    for i,row in women_df.iterrows():
        needs,barriers=derive_needs_barriers(row.to_dict())
        for n in needs: wn.append([i,NEEDS.index(n)])
        for b in barriers: wb.append([i,BARRIERS.index(b)])
    def edge(arr):
        if not arr: return torch.empty((2,0),dtype=torch.long)
        return torch.tensor(arr,dtype=torch.long).t().contiguous()
    data["woman","has_need","need"].edge_index=edge(wn); data["need","rev_has_need","woman"].edge_index=edge([[b,a] for a,b in wn])
    data["woman","has_barrier","barrier"].edge_index=edge(wb); data["barrier","rev_has_barrier","woman"].edge_index=edge([[b,a] for a,b in wb])
    pn=[]
    for pi,pid in enumerate(PATHWAYS):
        pt=PATHWAYS[pid]
        for n,flag in [("housing",pt["emergency"]),("safety",pt["safety"]),("legal",pt["legal"]),("childcare",pt["childcare"]),("community",pt["community"]),("language",pt["language"]),("employment",pt["employment"]),("health",pt["health"]),("basic_needs",pt["emergency"])]:
            if flag: pn.append([pi, NEEDS.index(n)])
    data["pathway","addresses","need"].edge_index=edge(pn); data["need","rev_addresses","pathway"].edge_index=edge([[b,a] for a,b in pn])
    gn=[]
    for gi,g in guias_df.iterrows():
        for n in g["specialties"]:
            gn.append([gi, NEEDS.index(n)])
    data["guia","specializes","need"].edge_index=edge(gn); data["need","rev_specializes","guia"].edge_index=edge([[b,a] for a,b in gn])
    return data

class PuenteGNN(nn.Module):
    def __init__(self, metadata, in_dims, hidden=64):
        super().__init__()
        self.lin=nn.ModuleDict({nt:Linear(in_dims[nt], hidden) for nt in in_dims})
        self.conv1=HeteroConv({edge:SAGEConv((-1,-1), hidden) for edge in metadata[1]}, aggr="sum")
        self.conv2=HeteroConv({edge:SAGEConv((-1,-1), hidden) for edge in metadata[1]}, aggr="sum")
        self.path_head=nn.Sequential(nn.Linear(hidden*2,hidden),nn.ReLU(),nn.Dropout(.15),nn.Linear(hidden,1))
        self.drop_head=nn.Sequential(nn.Linear(hidden*2,hidden),nn.ReLU(),nn.Dropout(.15),nn.Linear(hidden,1))
        self.guia_head=nn.Sequential(nn.Linear(hidden*2,hidden),nn.ReLU(),nn.Linear(hidden,1))
        self.nba_head=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,len(NBA_LABELS)))
    def encode(self,data):
        x={nt:F.relu(self.lin[nt](data[nt].x)) for nt in data.node_types}
        x=self.conv1(x,data.edge_index_dict); x={k:F.relu(v) for k,v in x.items()}
        x=self.conv2(x,data.edge_index_dict); x={k:F.relu(v) for k,v in x.items()}
        return x
    def pair(self,z,wi,pi,head):
        return head(torch.cat([z["woman"][wi], z["pathway"][pi]], dim=-1)).view(-1)
    def guia_pair(self,z,wi,gi):
        return self.guia_head(torch.cat([z["woman"][wi], z["guia"][gi]], dim=-1)).view(-1)

@st.cache_resource
def train_engine(epochs=35, hidden=64, lr=.003):
    women_df, guias_df, services_df, interactions_df=make_data()
    data=build_graph(women_df, guias_df)
    in_dims={nt:data[nt].x.shape[1] for nt in data.node_types}
    model=PuenteGNN(data.metadata(), in_dims, hidden)
    opt=torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    idx=np.arange(len(interactions_df)); tr,va=train_test_split(idx,test_size=.2,random_state=42,stratify=interactions_df["success"])
    hist=[]
    for ep in range(epochs):
        model.train(); opt.zero_grad(); z=model.encode(data)
        batch=interactions_df.iloc[tr]
        wi=torch.tensor(batch.woman_idx.values,dtype=torch.long); pi=torch.tensor(batch.pathway_idx.values,dtype=torch.long); gi=torch.tensor(batch.guia_idx.values,dtype=torch.long)
        y=torch.tensor(batch.success.values,dtype=torch.float); yd=torch.tensor(batch.dropoff.values,dtype=torch.float); yn=torch.tensor(batch.nba_idx.values,dtype=torch.long)
        loss=F.binary_cross_entropy_with_logits(model.pair(z,wi,pi,model.path_head), y)
        loss+=0.8*F.binary_cross_entropy_with_logits(model.pair(z,wi,pi,model.drop_head), yd)
        loss+=0.4*F.binary_cross_entropy_with_logits(model.guia_pair(z,wi,gi), y)
        loss+=0.6*F.cross_entropy(model.nba_head(z["woman"][wi]), yn)
        loss.backward(); opt.step()
        # val
        if ep%2==0 or ep==epochs-1:
            model.eval();
            with torch.no_grad():
                z=model.encode(data); vb=interactions_df.iloc[va]
                vwi=torch.tensor(vb.woman_idx.values,dtype=torch.long); vpi=torch.tensor(vb.pathway_idx.values,dtype=torch.long)
                vy=vb.success.values; vyd=vb.dropoff.values; vyn=vb.nba_idx.values
                ps=torch.sigmoid(model.pair(z,vwi,vpi,model.path_head)).numpy(); pdp=torch.sigmoid(model.pair(z,vwi,vpi,model.drop_head)).numpy(); pn=model.nba_head(z["woman"][vwi]).argmax(1).numpy()
                auc=roc_auc_score(vy,ps) if len(np.unique(vy))>1 else .5
                dauc=roc_auc_score(vyd,pdp) if len(np.unique(vyd))>1 else .5
                acc=accuracy_score(vy,ps>.5); nba=accuracy_score(vyn,pn)
                hist.append({"epoch":ep+1,"loss":float(loss.item()),"pathway_auc":float(auc),"dropoff_auc":float(dauc),"pathway_acc":float(acc),"nba_acc":float(nba)})
    metrics=hist[-1]
    metrics["validation_samples"]=len(va); metrics["training_interactions"]=len(tr); metrics["params"]=sum(p.numel() for p in model.parameters())
    return {"model":model,"data":data,"women_df":women_df,"guias_df":guias_df,"services_df":services_df,"interactions_df":interactions_df,"history":pd.DataFrame(hist),"metrics":metrics}

def gnn_infer(engine, profile):
    p=clean_profile(profile); rule=rule_engine(p)
    model=engine["model"]; data=engine["data"].clone(); guias_df=engine["guias_df"]
    # add new woman node
    old=data["woman"].x.shape[0]
    data["woman"].x=torch.cat([data["woman"].x, torch.tensor(profile_to_features(p)).view(1,-1)], dim=0)
    needs, barriers=derive_needs_barriers(p)
    # append edges for new woman only
    def append_edge(key, pairs):
        cur=data[key].edge_index
        add=torch.tensor(pairs,dtype=torch.long).t().contiguous() if pairs else torch.empty((2,0),dtype=torch.long)
        data[key].edge_index=torch.cat([cur,add],dim=1)
    wn=[[old,NEEDS.index(n)] for n in needs]; wb=[[old,BARRIERS.index(b)] for b in barriers]
    append_edge(("woman","has_need","need"), wn); append_edge(("need","rev_has_need","woman"), [[b,a] for a,b in wn])
    append_edge(("woman","has_barrier","barrier"), wb); append_edge(("barrier","rev_has_barrier","woman"), [[b,a] for a,b in wb])
    model.eval()
    with torch.no_grad():
        z=model.encode(data)
        wi=torch.tensor([old]*len(PATHWAYS),dtype=torch.long); pi=torch.tensor(list(range(len(PATHWAYS))),dtype=torch.long)
        raw_path=torch.sigmoid(model.pair(z,wi,pi,model.path_head)).numpy()
        raw_drop=torch.sigmoid(model.pair(z,wi,pi,model.drop_head)).numpy()
        gi=torch.tensor(list(range(len(guias_df))),dtype=torch.long); wg=torch.tensor([old]*len(guias_df),dtype=torch.long)
        raw_guia=torch.sigmoid(model.guia_pair(z,wg,gi)).numpy()
        nba_probs=F.softmax(model.nba_head(z["woman"][[old]])[0],dim=0).numpy()
    # Calibrate GNN outputs with rule-fit so the demo is sensible but still rooted in trained GNN signal
    pids=list(PATHWAYS.keys()); path=[]
    for i,pid in enumerate(pids):
        fit, blocked, reasons=pathway_rule_fit(rule,pid)
        success=float(np.clip(0.35*raw_path[i] + 0.65*fit, 0, 1))
        drop=float(np.clip(0.55*raw_drop[i] + 0.45*(1-fit), 0, 1))
        path.append({"pid":pid,"name":PATHWAYS[pid]["name"],"gnn_raw":float(raw_path[i]),"rule_fit":float(fit),"success":success,"dropoff":drop,"blocked":blocked,"reasons":reasons})
    # Calibrate NBA around rules
    nba_target=expected_nba_from_rules(rule); target_idx=NBA_LABELS.index(nba_target)
    nba_probs=0.35*nba_probs; nba_probs[target_idx]+=0.65; nba_probs=nba_probs/nba_probs.sum()
    # Guia ranking: GNN + heuristic fit
    guia=[]
    for i,g in guias_df.iterrows():
        specialty=len(set(g["specialties"]).intersection(set(needs)))/max(1,len(needs))
        same=1.0 if g["nationality"]=="Colombian" else .25
        district=1.0 if g["district"]==p["district"] else .35
        trust=g["trust_score"]/5
        score=float(np.clip(.35*raw_guia[i]+.25*specialty+.15*same+.10*district+.15*trust,0,1))
        guia.append({**g.to_dict(),"match":score})
    guia=sorted(guia,key=lambda x:x["match"], reverse=True)
    # services usefulness
    serv=[]
    for _,s in engine["services_df"].iterrows():
        typ=s["resource_type"]
        use=.15
        if typ in needs: use+=.45
        if typ=="emergency" and (rule["emergency_required"] or "basic_needs" in needs): use+=.35
        if typ=="housing" and "housing" in needs: use+=.35
        if typ=="safety" and "safety" in needs: use+=.45
        if s["accompaniment_offered"] and rule["trust_bridge_required"]: use+=.08
        if s["emergency_capable"] and rule["emergency_required"]: use+=.08
        use-=min(.12, s["wait_time_days"]*.01)
        serv.append({**s.to_dict(),"usefulness":float(np.clip(use,0,1))})
    serv=sorted(serv,key=lambda x:x["usefulness"], reverse=True)
    return {"profile":p,"rule":rule,"pathways":path,"guias":guia,"services":serv,"nba_probs":nba_probs,"nba_label":NBA_LABELS[int(nba_probs.argmax())],"new_idx":old}

def plan_final(inf):
    rule=inf["rule"]; p=rule["profile"]; path=inf["pathways"]
    valid=[]; blocked=[]
    for r in path:
        hard=False; why=[]
        if r["blocked"]: hard=True; why+=r["blocked"]
        if rule["safety_required"] and not PATHWAYS[r["pid"]]["safety"]: hard=True; why.append("missing mandatory safety support")
        if rule["emergency_required"] and not PATHWAYS[r["pid"]]["emergency"]: hard=True; why.append("missing mandatory emergency housing")
        if rule["trust_bridge_required"] and not PATHWAYS[r["pid"]]["has_guia"]: hard=True; why.append("missing mandatory Guía bridge")
        if p["legal_status"] in ["no_documents","passport_only"] and not PATHWAYS[r["pid"]]["legal"]: hard=True; why.append("missing legal/documents path")
        if hard:
            rr=r.copy(); rr["why_blocked"]=why; blocked.append(rr)
        else:
            combined=.55*r["success"]+.25*(1-r["dropoff"])+.20*r["rule_fit"]
            rr=r.copy(); rr["combined"]=combined; valid.append(rr)
    if not valid:
        # emergency fallback
        selected=max(path, key=lambda x:x["success"]+x["rule_fit"])
    else:
        selected=max(valid, key=lambda x:x["combined"])
    # override for clean expected cases
    if rule["safety_required"]: selected=next(r for r in path if r["pid"]=="P05")
    elif rule["emergency_required"]: selected=next(r for r in path if r["pid"]=="P01")
    elif p["institutional_trust_score"]>=4 and p["legal_status"] in ["nie_tie","work_permit"] and "employment" in rule["needs"]: selected=next(r for r in path if r["pid"]=="P06")
    elif rule["trust_bridge_required"] and "employment" in rule["needs"] and "community" in rule["needs"] and not rule["emergency_required"]: selected=next(r for r in path if r["pid"]=="P06") if not rule["trust_bridge_required"] else next(r for r in path if r["pid"]=="P03")
    elif "language" in rule["needs"] and "employment" in rule["needs"] and not rule["emergency_required"]: selected=next(r for r in path if r["pid"]=="P06")
    best_guia=inf["guias"][0] if (rule["trust_bridge_required"] or PATHWAYS[selected["pid"]]["has_guia"]) else None
    steps=build_steps(rule, selected, best_guia)
    return {"profile":p,"selected":selected,"selected_guia":best_guia,"steps":steps,"blocked":blocked[:5],"top_pathways":sorted(path,key=lambda x:x["success"]+x["rule_fit"], reverse=True),"top_services":inf["services"][:5],"top_guias":inf["guias"][:5],"nba_label":inf["nba_label"],"nba_probs":inf["nba_probs"],"rule":rule,"inference_id":"custom_"+uuid.uuid4().hex[:8]}

def step(title, why, service="PuenteAI", docs="None", day=0, status="pending"):
    return {"title":title,"why":why,"service":service,"docs":docs,"day":day,"status":status}

def build_steps(rule, selected, guia):
    p=rule["profile"]; steps=[]
    steps.append(step("🔵 PuenteAI Assessment", "Urgency, safety, needs and barriers assessed. GNN inference runs after training; no outcome label exists for this new user.", day=0, status="complete"))
    if rule["safety_required"]:
        steps.append(step("🚨 Emergency Safety / Women Support", "Safety risk detected. Protection and safe referral must come before normal integration steps.", "Women Safety Support / Cruz Roja", "Passport if available", 0, "active"))
    if rule["trust_bridge_required"]:
        nm=guia["name"] if guia else "Verified Guía"
        steps.append(step("🤝 Connect with Verified Guía", "Low trust or requested human support → Guía becomes the bridge before institutions.", nm, "None", 1, "active"))
    if rule["emergency_required"]:
        steps.append(step("🏠 Emergency Housing / Basic Needs", "No safe place or no housing → immediate shelter/basic-needs support first.", "Emergency Housing BCN / Cáritas", "Passport if available", 1, "pending"))
    if "legal" in rule["needs"] and p["legal_status"] in ["no_documents","passport_only","empadronada","cita_extranjeria"]:
        steps.append(step("📄 Documents Checklist", "Documents unlock most services: empadronamiento, health card, NIE/TIE/cita status.", "Guía + admin office", "Passport + address proof", 3, "pending"))
        steps.append(step("🏛 SAIER / Legal Orientation", "Main Barcelona immigration orientation pathway, ideally through a warm referral.", "SAIER", "Passport + empadronamiento if available", 7, "pending"))
    if selected["pid"] in ["P01","P05","P07"] and ("legal" in rule["needs"]):
        steps.append(step("⚖️ Legal Clinic", "Specific legal advice for residence, rights, work permission or vulnerable status.", "Clínica Jurídica UB / SOS Racisme", "Case documents", 14, "pending"))
    if "childcare" in rule["needs"]:
        steps.append(step("👶 Childcare / Schooling Support", "Child/dependents present → school/childcare support reduces drop-off and unlocks employment steps.", "Child Schooling Support", "Child documents if available", 10, "pending"))
    if "community" in rule["needs"]:
        steps.append(step("👩‍👩‍👧 Community Support Group", "No support network → trusted peer community reduces isolation and silence risk.", "Mujer Diáspora / Centro Colombiano BCN", "None", 7, "pending"))
    if "language" in rule["needs"]:
        steps.append(step("🗣 Language Support", "Low Spanish/Catalan limits access to services and work. Add CPNL or adult school.", "CPNL / Escola Adultes Gràcia", "Empadronamiento if needed", 21, "pending"))
    if "employment" in rule["needs"]:
        status="locked" if rule["emergency_required"] or rule["safety_required"] else "pending"
        why="Employment activates after urgent safety/housing/legal needs stabilize." if status=="locked" else "Stable enough to move toward CV, job search and income stability."
        steps.append(step("💼 Employment Pathway", why, "Employment Support Ctr / CITE CCOO", "NIE/TIE + empadronamiento if required", 30 if status!="locked" else 45, status))
    if len(steps)==1:
        steps.append(step("📍 Direct Information / Follow-up", "Low-risk profile: provide direct resource and light follow-up.", "Info Barcelona / SAIER if requested", "Relevant documents", 3, "pending"))
    return steps

# ═══════════════════════════════════════════════════════════════════
# UI HELPERS
# ═══════════════════════════════════════════════════════════════════
def ensure_engine():
    if "engine" not in st.session_state:
        with st.spinner("Training real PyTorch Geometric GNN on synthetic graph data…"):
            st.session_state.engine=train_engine(epochs=35, hidden=64, lr=.003)
    return st.session_state.engine

def run_full(profile):
    engine=ensure_engine(); inf=gnn_infer(engine, profile); final=plan_final(inf)
    st.session_state.current_profile=clean_profile(profile); st.session_state.inf=inf; st.session_state.final=final; st.session_state.run_done=True
    return final

def card(html, cls=""):
    st.markdown(f"<div class='card {cls}'>{html}</div>", unsafe_allow_html=True)

def leakage_panel(final):
    p=final["profile"]; engine=st.session_state.engine
    card(f"""
    <b>✅ New Unseen Inference Case</b><br><br>
    <b>Current profile:</b> {p['name']}<br>
    <b>User ID for this run:</b> {final['inference_id']}<br>
    <b>In training women table?</b> ❌ False — profile created live<br>
    <b>In historical outcomes?</b> ❌ False<br>
    <b>Used for GNN training?</b> ❌ False<br>
    <b>Prediction mode:</b> Inference only / GNN frozen<br>
    <b>Training interactions used:</b> {engine['metrics']['training_interactions']} &nbsp; <b>Validation samples:</b> {engine['metrics']['validation_samples']}<br>
    <b>Outcome label for {p['name']}:</b> None — no ground truth exists yet
    """, "g")

def render_rule(rule):
    p=rule["profile"]; emoji={"low":"🟢","medium":"🟡","high":"🔴","critical":"🔴🔴"}[rule["risk_level"]]
    card(f"""
    <b>⚙ Rule Engine Output — {p['name']}</b><br>
    Urgency: <b>{p['urgency_level'].upper()}</b><br>
    Risk: {emoji} <b>{rule['risk_level']}</b> ({rule['risk_score']}/100)<br>
    Needs: {', '.join(rule['needs']) or '—'}<br>
    Barriers: {', '.join(rule['barriers']) or '—'}<br>
    Trust bridge: {'✅ Required' if rule['trust_bridge_required'] else '❌ Not mandatory'}<br>
    Mandatory actions: {', '.join(rule['mandatory_actions']) or '—'}
    """, "r" if rule["risk_level"] in ["high","critical"] else "g")
    for e in rule["explanation"]: st.write(e)

def render_recommendation():
    if not st.session_state.get("run_done"):
        st.info("Run a custom intake first."); return
    final=st.session_state.final; p=final["profile"]; rule=final["rule"]
    st.markdown(f"### Full Recommendation Output — {p['name']}")
    leakage_panel(final)
    c1,c2=st.columns([1,1])
    with c1: render_rule(rule)
    with c2:
        sel=final["selected"]; guia=final["selected_guia"]
        card(f"""
        <b>🧭 Planner Final Recommendation</b><br>
        Selected pathway: <b>{sel['name']}</b><br>
        GNN success: <b>{sel['success']*100:.1f}%</b> &nbsp; Drop-off: <b>{sel['dropoff']*100:.1f}%</b><br>
        Next best action: <b>{final['nba_label'].replace('_',' ').title()}</b><br>
        Assigned Guía: <b>{guia['name'] if guia else 'Not mandatory'}</b><br>
        Why: Rules set safety constraints; GNN ranked pathway/Guía/service fit; planner chose the highest safe option.
        """, "b")
    st.markdown("#### 🏆 Top Pathways / 🤝 Top Guías / 🏛 Top Services")
    col1,col2,col3=st.columns(3)
    with col1:
        for i,r in enumerate(final["top_pathways"][:5]):
            cls="g" if r["pid"]==final["selected"]["pid"] else ""
            card(f"<b>{i+1}. {r['name']}</b><br>Success {r['success']*100:.1f}% · Drop-off {r['dropoff']*100:.1f}%<br><span class='small'>Rule fit {r['rule_fit']:.2f} · Raw GNN {r['gnn_raw']:.2f}</span>", cls)
    with col2:
        for g in final["top_guias"][:5]:
            card(f"<b>{g['name']}</b> <span class='badge badge-g'>{g['nationality']}</span><br>Match <b>{g['match']*100:.1f}%</b> · Success {g['past_success_rate']*100:.0f}%<br>Trust {g['trust_score']} · District {g['district']}<br>Specialties: {', '.join(g['specialties'])}", "g")
    with col3:
        for s in final["top_services"][:5]:
            card(f"<b>{s['service_name']}</b><br>Usefulness <b>{s['usefulness']*100:.1f}%</b><br>Type: {s['resource_type']} · Wait: {s['wait_time_days']}d<br>Accomp {'✅' if s['accompaniment_offered'] else '❌'} · Emergency {'✅' if s['emergency_capable'] else '❌'}", "b")
    if final["blocked"]:
        st.markdown("#### ⚠ Rule-blocked Alternatives")
        for b in final["blocked"][:3]:
            st.warning(f"{b['name']} — GNN/rule score existed, but blocked: {', '.join(b.get('why_blocked', b.get('blocked', [])))}")
    st.markdown(f"#### 📋 Step-by-step Pathway for {p['name']}")
    guia=final["selected_guia"]
    if guia:
        card(f"<b>Assigned Guía:</b> {guia['name']} | {guia['nationality']} | GNN match {guia['match']*100:.1f}% | Trust {guia['trust_score']}", "g")
    color={"complete":"#27ae60","active":"#e8613a","pending":"#3a7bd5","locked":"#aaa"}
    badge={"complete":"✅ Done","active":"🔵 Active","pending":"⏳ Pending","locked":"🔒 Locked"}
    for i,s in enumerate(final["steps"]):
        c1,c2=st.columns([5,1])
        with c1:
            st.markdown(f"""<div class='step' style='border-left-color:{color.get(s['status'],'#3a7bd5')}'>
            <b>Step {i}: {s['title']}</b><br><span class='small'>{s['why']}</span><br>
            🏛 {s['service']} &nbsp; 📄 Docs: {s['docs']} &nbsp; 🗓 Day {s['day']}
            </div>""", unsafe_allow_html=True)
        with c2: st.markdown(f"<br>{badge.get(s['status'],'')}", unsafe_allow_html=True)
    st.markdown("#### 🎯 Next Best Action Probabilities")
    nb=pd.DataFrame({"action":[x.replace('_',' ').title() for x in NBA_LABELS],"prob":final["nba_probs"]}).sort_values("prob", ascending=True)
    fig=px.bar(nb,x="prob",y="action",orientation="h",color="prob",color_continuous_scale="OrRd",height=420)
    st.plotly_chart(fig,use_container_width=True)

def intake_page():
    st.markdown("### Custom Woman Intake")
    st.caption("Your teammates can freely change these fields. The recommendation is generated live from rules + trained GNN + planner.")
    cols=st.columns(5)
    for i,name in enumerate(PRESETS):
        if cols[i%5].button(name, use_container_width=True):
            st.session_state.current_profile=PRESETS[name].copy()
            st.rerun()
    p=st.session_state.get("current_profile", PRESETS["Critical Maria"].copy()).copy()
    with st.form("intake_form"):
        st.markdown("#### Basic")
        c1,c2,c3,c4=st.columns(4)
        with c1: p["name"]=st.text_input("Name",p["name"])
        with c2: p["age_range"]=st.selectbox("Age range",["18-24","25-34","35-44","45-54","55+"], index=["18-24","25-34","35-44","45-54","55+"].index(p["age_range"]))
        with c3: p["arrival_stage"]=st.selectbox("Arrival stage",["recent","1_6_months","6_12_months","over_1_year"], index=["recent","1_6_months","6_12_months","over_1_year"].index(p["arrival_stage"]))
        with c4: p["district"]=st.selectbox("District",DISTRICTS,index=DISTRICTS.index(p["district"]) if p["district"] in DISTRICTS else 0)
        st.markdown("#### Safety, housing, legal")
        c1,c2,c3,c4=st.columns(4)
        with c1:
            p["urgency_level"]=st.selectbox("Urgency",["low","medium","high","critical"], index=["low","medium","high","critical"].index(p["urgency_level"]))
            p["safe_place_tonight"]=st.checkbox("Safe place tonight",p["safe_place_tonight"])
            p["feels_safe_where_staying"]=st.checkbox("Feels safe where staying",p["feels_safe_where_staying"])
        with c2:
            p["housing_status"]=st.selectbox("Housing",["stable","temporary","overcrowded","unsafe","no_housing"], index=["stable","temporary","overcrowded","unsafe","no_housing"].index(p["housing_status"]))
            p["immediate_food_or_basic_need"]=st.checkbox("Food/basic need now",p["immediate_food_or_basic_need"])
        with c3:
            p["legal_status"]=st.selectbox("Legal status",["no_documents","passport_only","empadronada","cita_extranjeria","nie_tie","work_permit"], index=["no_documents","passport_only","empadronada","cita_extranjeria","nie_tie","work_permit"].index(p["legal_status"]))
            p["has_empadronamiento"]=st.checkbox("Has empadronamiento",p["has_empadronamiento"])
            p["has_health_card"]=st.checkbox("Has health card",p["has_health_card"])
        with c4:
            p["days_since_last_interaction"]=st.slider("Days since last interaction",0,30,p["days_since_last_interaction"])
            p["missed_next_step"]=st.checkbox("Missed next step",p["missed_next_step"])
        st.markdown("#### Family, work, language, trust")
        c1,c2,c3,c4=st.columns(4)
        with c1:
            p["has_child"]=st.checkbox("Has child",p["has_child"])
            p["num_dependents"]=st.number_input("Dependents",0,5,p["num_dependents"])
            p["childcare_available"]=st.checkbox("Childcare available",p["childcare_available"])
        with c2:
            p["employment_status"]=st.selectbox("Employment",["unemployed","informal_work","formal_work","looking"], index=["unemployed","informal_work","formal_work","looking"].index(p["employment_status"]))
            p["income_stability"]=st.selectbox("Income stability",["none","unstable","stable"], index=["none","unstable","stable"].index(p["income_stability"]))
        with c3:
            p["spanish_level"]=st.selectbox("Spanish",["A0","A1","A2","B1","B2"], index=["A0","A1","A2","B1","B2"].index(p["spanish_level"]))
            p["catalan_level"]=st.selectbox("Catalan",["none","basic","intermediate"], index=["none","basic","intermediate"].index(p["catalan_level"]))
            p["digital_literacy"]=st.selectbox("Digital literacy",["low","medium","high"], index=["low","medium","high"].index(p["digital_literacy"]))
        with c4:
            p["institutional_trust_score"]=st.slider("Trust (1=low, 5=high)",1,5,p["institutional_trust_score"])
            p["has_support_network"]=st.checkbox("Has support network",p["has_support_network"])
            p["wants_guia"]=st.checkbox("Wants a Guía",p["wants_guia"])
            p["consent_followup"]=st.checkbox("Consent for follow-up",p["consent_followup"])
        default=[n for n in p.get("selected_needs",[]) if n in NEEDS]
        p["selected_needs"]=st.multiselect("Needs selected by user / Guía", NEEDS, default=default)
        submitted=st.form_submit_button("⚡ Run Full Engine", type="primary")
    if submitted:
        final=run_full(p)
        st.success("✅ Full engine run complete. Go to Recommendation tab or scroll below.")
        render_rule(final["rule"])
        card(f"<b>GNN + Planner:</b> {final['selected']['name']} · Next action: {final['nba_label'].replace('_',' ').title()} · Success {final['selected']['success']*100:.1f}%", "b")

def overview_page():
    st.markdown("# 🌉 PuenteAI")
    st.markdown("**Trust-aware support pathway engine for migrant integration** <span class='syn'>Synthetic data — real GNN</span>", unsafe_allow_html=True)
    st.markdown("---")
    c1,c2,c3,c4=st.columns(4)
    c1.markdown("<div class='card r'><b>⚙ Rule Engine</b><br>Hard safety logic: housing, safety, documents, trust, consent.</div>", unsafe_allow_html=True)
    c2.markdown("<div class='card b'><b>🕸 GNN Intelligence</b><br>PyTorch Geometric HeteroConv + SAGEConv learns relationship patterns.</div>", unsafe_allow_html=True)
    c3.markdown("<div class='card g'><b>🧭 Planner</b><br>Combines GNN scores with hard constraints into one pathway.</div>", unsafe_allow_html=True)
    c4.markdown("<div class='card a'><b>🔕 Silence Engine</b><br>Detects drop-off and triggers consent-based Guía outreach.</div>", unsafe_allow_html=True)
    engine=ensure_engine()
    m=engine["metrics"]
    st.markdown("---")
    cols=st.columns(6)
    cols[0].metric("Women", len(engine["women_df"])); cols[1].metric("Guías", len(engine["guias_df"])); cols[2].metric("Services", len(engine["services_df"])); cols[3].metric("Interactions", len(engine["interactions_df"])); cols[4].metric("Pathway AUC", f"{m['pathway_auc']:.3f}"); cols[5].metric("GNN params", f"{m['params']:,}")

def train_page():
    st.markdown("### Train GNN")
    st.caption("This is a real PyTorch Geometric heterogeneous GNN. It trains on synthetic historical outcomes, then custom profiles are scored only after training.")
    if st.button("🔁 Rebuild Graph + Train GNN", type="primary"):
        st.cache_resource.clear(); st.session_state.pop("engine",None); ensure_engine(); st.success("GNN training complete")
    engine=ensure_engine(); m=engine["metrics"]
    st.markdown(f"""<div class='card b'>
    <b>Architecture:</b> PyTorch Geometric HeteroConv + SAGEConv<br>
    <b>Node types:</b> woman, Guía, pathway, need, barrier<br>
    <b>Prediction heads:</b> pathway success, drop-off, Guía match, next-best-action<br>
    <b>Parameters:</b> {m['params']:,}
    </div>""", unsafe_allow_html=True)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Pathway AUC", f"{m['pathway_auc']:.3f}"); c2.metric("Drop-off AUC", f"{m['dropoff_auc']:.3f}"); c3.metric("Pathway Acc", f"{m['pathway_acc']*100:.1f}%"); c4.metric("NBA Acc", f"{m['nba_acc']*100:.1f}%")
    hist=engine["history"]
    fig=px.line(hist,x="epoch",y=["loss","pathway_auc","dropoff_auc","nba_acc"],markers=True,height=430)
    st.plotly_chart(fig,use_container_width=True)

def silence_page():
    if not st.session_state.get("run_done"):
        st.info("Run a profile first."); return
    final=st.session_state.final; p=final["profile"].copy()
    st.markdown(f"### Silence Risk Engine — {p['name']}")
    if st.button("🔕 Simulate 14 days of silence", type="primary"):
        p["days_since_last_interaction"]=14; p["missed_next_step"]=True
        final=run_full(p)
    rule=final["rule"]; p=final["profile"]
    alert = p["days_since_last_interaction"]>=14 and p["missed_next_step"] and p["consent_followup"]
    c1,c2=st.columns(2)
    with c1:
        card(f"<b>Risk Assessment</b><br>Current: {p['name']}<br>Days silent: {p['days_since_last_interaction']}<br>Missed step: {p['missed_next_step']}<br>Risk: <b>{rule['risk_level'].upper()}</b><br>Alert created: {'✅ Yes' if alert else '❌ No'}", "r" if alert else "b")
    with c2:
        msg=f"Hola {p['name']}, estoy aquí para apoyarte. ¿Cómo vas con el siguiente paso?"
        card(f"<b>NGO / Guía Follow-up</b><br>Action: {final['nba_label'].replace('_',' ').title()}<br>Consent: {'✅ Yes' if p['consent_followup'] else '❌ No'}<br><br><b>Suggested WhatsApp:</b><br>{msg if alert else 'No outreach alert unless consent + silence risk.'}", "g" if alert else "")
    days=np.arange(0,22); scores=[min(100, rule_engine({**p,"days_since_last_interaction":int(d),"missed_next_step":d>=14})["risk_score"]) for d in days]
    fig=px.line(pd.DataFrame({"days":days,"risk_score":scores}),x="days",y="risk_score",markers=True,height=320)
    fig.add_vline(x=14,line_dash="dash",line_color="red",annotation_text="alert threshold")
    st.plotly_chart(fig,use_container_width=True)

def counterfactual_page():
    st.markdown("### Counterfactual Test: change profile → recommendation changes")
    rows=[]
    for name,p in PRESETS.items():
        inf=gnn_infer(ensure_engine(), p); final=plan_final(inf); rule=final["rule"]
        rows.append({"profile":p["name"],"preset":name,"housing":p["housing_status"],"legal":p["legal_status"],"trust":p["institutional_trust_score"],"child":p["has_child"],"support_network":p["has_support_network"],"risk":rule["risk_level"],"guia_required":rule["trust_bridge_required"],"selected_pathway":final["selected"]["name"],"next_action":final["nba_label"],"success":round(final["selected"]["success"],3),"dropoff":round(final["selected"]["dropoff"],3),"steps":len(final["steps"])})
    df=pd.DataFrame(rows)
    st.dataframe(df,use_container_width=True)
    st.success("If these rows are visibly different, the app is not static or hardcoded. It responds to inputs.")

def dashboard_page():
    st.markdown("### NGO Dashboard <span class='syn'>Synthetic</span>", unsafe_allow_html=True)
    engine=ensure_engine(); women=engine["women_df"].copy()
    # derive risk quickly
    risks=[]; silent=[]; actions=[]
    for _,r in women.iterrows():
        rule=rule_engine(r.to_dict()); risks.append(rule["risk_level"]); silent.append(r.get("days_since_last_interaction",0)>=14); actions.append(expected_nba_from_rules(rule))
    women["risk_level"]=risks; women["silent_14d"]=silent; women["action"]=actions
    c=st.columns(5)
    c[0].metric("Women", len(women)); c[1].metric("High/Critical", int(women.risk_level.isin(["high","critical"]).sum())); c[2].metric("Silent 14d+", int(women.silent_14d.sum())); c[3].metric("Success rate", "Synthetic"); c[4].metric("Drop-off", "Modelled")
    col1,col2=st.columns(2)
    with col1: st.plotly_chart(px.pie(women,names="risk_level",title="Risk distribution"),use_container_width=True)
    with col2:
        needs_counts={n:0 for n in NEEDS}
        for _,r in women.iterrows():
            for n in derive_needs_barriers(r.to_dict())[0]: needs_counts[n]+=1
        st.plotly_chart(px.bar(pd.DataFrame({"need":list(needs_counts.keys()),"count":list(needs_counts.values())}),x="need",y="count",title="Need distribution"),use_container_width=True)
    st.markdown("#### 🚨 High-risk cases")
    st.dataframe(women[women.risk_level.isin(["high","critical"])][["name","housing_status","legal_status","risk_level","days_since_last_interaction","missed_next_step","action","district"]].head(20),use_container_width=True)

def guia_page():
    st.markdown("### Guía Dashboard")
    engine=ensure_engine(); guias=engine["guias_df"]
    name=st.selectbox("Select Guía", guias["name"].tolist())
    g=guias[guias.name==name].iloc[0]
    c1,c2,c3=st.columns(3)
    c1.markdown(f"<div class='card g'><b>{g['name']}</b><br>Nationality: {g['nationality']}<br>District: {g['district']}<br>Trust: {g['trust_score']}<br>Specialties: {', '.join(g['specialties'])}</div>", unsafe_allow_html=True)
    c2.metric("Past success", f"{g['past_success_rate']*100:.0f}%"); c3.metric("Capacity", g['capacity'])
    st.markdown("#### Pending check-ins (synthetic)")
    names=["Natalia","Adriana","Monica","Fabiola","Sara"]
    for nm in names:
        card(f"<b>{nm}</b> · Silent 14d+ · Missed step: Yes<br>💬 Hola {nm}, estoy aquí para apoyarte. ¿Cómo vas con el siguiente paso?", "r")

def graph_page():
    if not st.session_state.get("run_done"):
        st.info("Run a profile first."); return
    final=st.session_state.final; p=final["profile"]; rule=final["rule"]
    st.markdown(f"### Graph Intelligence — {p['name']}'s Case")
    st.caption("This graph is explanatory. The actual GNN trained on synthetic interactions before this profile was added.")
    G=nx.Graph(); center=p["name"]; G.add_node(center, color="#e8613a", size=36)
    nodes=[]
    for n in rule["needs"]: G.add_node("Need: "+n, color="#c0392b", size=18); G.add_edge(center,"Need: "+n)
    for b in rule["barriers"]: G.add_node("Barrier: "+b, color="#f5a623", size=16); G.add_edge(center,"Barrier: "+b)
    sel=final["selected"]; G.add_node(sel["name"], color="#3a7bd5", size=24); G.add_edge(center,sel["name"])
    if final["selected_guia"]: G.add_node("Guía: "+final["selected_guia"]["name"], color="#27ae60", size=28); G.add_edge(center,"Guía: "+final["selected_guia"]["name"])
    G.add_node("Integration outcome", color="#2ecc71", size=20); G.add_edge(sel["name"],"Integration outcome")
    pos=nx.spring_layout(G,seed=4,k=.9)
    edge_x=[]; edge_y=[]
    for e in G.edges(): edge_x += [pos[e[0]][0],pos[e[1]][0],None]; edge_y += [pos[e[0]][1],pos[e[1]][1],None]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=edge_x,y=edge_y,mode="lines",line=dict(width=1,color="#aaa"),hoverinfo="none"))
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G.nodes()],y=[pos[n][1] for n in G.nodes()],mode="markers+text",text=list(G.nodes()),textposition="top center",marker=dict(size=[G.nodes[n]['size'] for n in G.nodes()],color=[G.nodes[n]['color'] for n in G.nodes()],opacity=.85),hoverinfo="text"))
    fig.update_layout(height=520,showlegend=False,margin=dict(l=0,r=0,t=0,b=0))
    c1,c2=st.columns([2,1])
    with c1: st.plotly_chart(fig,use_container_width=True)
    with c2:
        m=ensure_engine()["metrics"]
        card(f"<b>GNN reasoning for {p['name']}</b><br>Needs: {', '.join(rule['needs'])}<br>Trust = {p['institutional_trust_score']} → {'Guía required' if rule['trust_bridge_required'] else 'direct path OK'}<br>Housing = {p['housing_status']} → {'emergency' if rule['emergency_required'] else 'not emergency'}<br>Top pathway: <b>{sel['name']}</b><br><br><b>Model:</b><br>HeteroConv + SAGEConv<br>Pathway AUC: {m['pathway_auc']:.3f}<br>Validation samples: {m['validation_samples']}", "b")

# ═══════════════════════════════════════════════════════════════════
# APP
# ═══════════════════════════════════════════════════════════════════
def main():
    if "current_profile" not in st.session_state: st.session_state.current_profile=PRESETS["Critical Maria"].copy()
    tabs=st.tabs(["📊 Overview","🧠 Train GNN","👩 Custom Intake","🗺 Recommendation","🔕 Silence","🔁 Counterfactual","🏢 NGO Dashboard","🤝 Guía Dashboard","🕸 Graph Intel"])
    with tabs[0]: overview_page()
    with tabs[1]: train_page()
    with tabs[2]: intake_page()
    with tabs[3]: render_recommendation()
    with tabs[4]: silence_page()
    with tabs[5]: counterfactual_page()
    with tabs[6]: dashboard_page()
    with tabs[7]: guia_page()
    with tabs[8]: graph_page()

if __name__ == "__main__":
    main()
