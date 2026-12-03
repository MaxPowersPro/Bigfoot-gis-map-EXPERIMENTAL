import streamlit as st
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
from shapely.geometry import Point
from shapely.ops import unary_union
from streamlit_js_eval import get_geolocation
import random
import xml.etree.ElementTree as ET
from datetime import datetime
import requests
import numpy as np
import pandas as pd
import os
import io
import wave
import json
import html
from data.data_loader import load_and_standardize_dataset

st.set_page_config(
    page_title="Bigfoot Field Analysis Platform",
    page_icon="👣",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_bfro_clean_data(path="data/bfro_reports_clean.csv"):
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception:
            return []

    records = []
    for _, row in df.iterrows():
        real_terrain = row.get("terrain_roughness_score")
        records.append({
            "id": str(row.get("report_id", "")),
            "report_id": str(row.get("report_id", "")),
            "title": str(row.get("title", "BFRO Report")) if pd.notna(row.get("title")) else "BFRO Report",
            "summary": str(row.get("summary", "")) if pd.notna(row.get("summary")) else "",
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "event_date": str(row.get("event_date", "N/A")) if pd.notna(row.get("event_date")) else "N/A",
            "class_rating": str(row.get("class_rating", "Unclassified")) if pd.notna(row.get("class_rating")) else "Unclassified",
            "county": str(row.get("county", "")) if pd.notna(row.get("county")) else "",
            "source": "BFRO",
            "real_terrain_roughness": float(real_terrain) if pd.notna(real_terrain) else None,
        })
    return records

raw_sightings_bfro = load_bfro_clean_data()

def load_campsites_direct(path="data/campsites.csv"):
    """Direct reader for data/campsites.csv (columns: name,type,latitude,longitude,notes)."""
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception:
            return []

    df.columns = [str(c).strip().lower() for c in df.columns]
    if "latitude" not in df.columns or "longitude" not in df.columns:
        return []

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"])

    records = []
    for _, row in df.iterrows():
        records.append({
            "name": str(row.get("name", "Dispersed Campsite")).strip() if pd.notna(row.get("name")) and str(row.get("name")).strip() else "Dispersed Campsite",
            "type": str(row.get("type", "Primitive / Dispersed")).strip() if pd.notna(row.get("type")) and str(row.get("type")).strip() else "Primitive / Dispersed",
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "notes": str(row.get("notes", "")).strip() if pd.notna(row.get("notes")) else "",
        })
    return records

def load_junk_drawer_data(path="data/junk_drawer.csv"):
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception:
            return []
    return df.to_dict("records")

def load_researcher_archives_data(path="data/researcher_archives.csv"):
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception:
            return []
    return df.to_dict("records")

def load_john_green_data(path="data/john_green_incidents_clean.csv"):
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception:
            return []

    records = []
    for _, row in df.iterrows():
        town = str(row.get("i_nearest_town", "")) if pd.notna(row.get("i_nearest_town")) else ""
        state = str(row.get("i_state_prov", "")) if pd.notna(row.get("i_state_prov")) else ""
        title = f"Historical Account near {town}, {state}" if town else f"Historical Account, {state}"
        has_tracks = pd.notna(row.get("i_tracks")) or pd.notna(row.get("i_cast_made"))
        citation = str(row.get("i_name", "")) if pd.notna(row.get("i_name")) else "John Green Historical Archive"
        narrative = str(row.get("i_account_of_incident", "")) if pd.notna(row.get("i_account_of_incident")) else ""
        summary_text = narrative if narrative else f"(No narrative on file — citation: {citation})"

        real_terrain = row.get("terrain_roughness_score")
        records.append({
            "id": f"JG-{row.get('i_incident_id', '')}",
            "report_id": f"JG-{row.get('i_incident_id', '')}",
            "title": title,
            "summary": summary_text,
            "citation": citation,
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "event_date": str(row.get("i_observation_date", "N/A")),
            "class_rating": "Historical Account",
            "has_physical_evidence": bool(has_tracks),
            "county": str(row.get("i_county", "")) if pd.notna(row.get("i_county")) else "",
            "state": state,
            "source": "John Green Historical Archive",
            "real_terrain_roughness": float(real_terrain) if pd.notna(real_terrain) else None,
        })
    return records

def load_renner_bfro_data(
    local_path="data/bfro_reports_geocoded.csv",
    fallback_url="https://raw.githubusercontent.com/timothyrenner/bfro_sightings_data/master/bfro_reports_geocoded.csv",
):
    df = None
    if os.path.exists(local_path):
        try:
            df = pd.read_csv(local_path)
        except Exception:
            try:
                df = pd.read_csv(local_path, engine="python", on_bad_lines="skip")
            except Exception:
                df = None

    if df is None:
        try:
            df = pd.read_csv(fallback_url)
        except Exception:
            try:
                df = pd.read_csv(fallback_url, engine="python", on_bad_lines="skip")
            except Exception:
                return []

    records = []
    for _, row in df.iterrows():
        lat_val = row.get("latitude")
        lon_val = row.get("longitude")
        if pd.isna(lat_val) or pd.isna(lon_val):
            continue

        raw_num = row.get("number", row.get("report_id", ""))
        rep_id = str(int(float(raw_num))) if pd.notna(raw_num) and str(raw_num).replace(".", "", 1).isdigit() else str(raw_num).strip()

        title = str(row.get("title", "BFRO Report")) if pd.notna(row.get("title")) else "BFRO Report"
        observed = str(row.get("observed", row.get("summary", ""))) if pd.notna(row.get("observed", row.get("summary"))) else ""
        ev_date = str(row.get("date", row.get("event_date", "N/A"))) if pd.notna(row.get("date", row.get("event_date"))) else "N/A"
        cls_raw = str(row.get("classification", row.get("class_rating", "Unclassified"))) if pd.notna(row.get("classification", row.get("class_rating"))) else "Unclassified"
        if cls_raw in ["Class A", "Class B", "Class C"] or "Class" in cls_raw:
            class_rating = cls_raw
        elif cls_raw in ["A", "B", "C"]:
            class_rating = f"Class {cls_raw}"
        else:
            class_rating = cls_raw

        records.append({
            "id": rep_id,
            "report_id": rep_id,
            "title": title,
            "summary": observed,
            "latitude": float(lat_val),
            "longitude": float(lon_val),
            "event_date": ev_date,
            "class_rating": class_rating,
            "county": str(row.get("county", "")) if pd.notna(row.get("county")) else "",
            "state": str(row.get("state", "")) if pd.notna(row.get("state")) else "",
            "source": "BFRO (Renner Geocoded)",
            "real_terrain_roughness": None,
        })
    return records


def merge_bfro_deduplicated(primary_bfro, renner_bfro):
    seen_ids = set()
    seen_coord_dates = set()
    merged = []

    for rec in primary_bfro:
        rid = str(rec.get("report_id", "")).strip()
        if rid and rid.lower() != "nan":
            seen_ids.add(rid)
        lat_v, lon_v = rec.get("latitude"), rec.get("longitude")
        if lat_v is not None and lon_v is not None:
            seen_coord_dates.add((round(float(lat_v), 3), round(float(lon_v), 3), str(rec.get("event_date", "N/A")).strip()))
        merged.append(rec)

    for rec in renner_bfro:
        rid = str(rec.get("report_id", "")).strip()
        if rid and rid in seen_ids:
            continue
        lat_v, lon_v = rec.get("latitude"), rec.get("longitude")
        if lat_v is None or lon_v is None:
            continue
        coord_key = (round(float(lat_v), 3), round(float(lon_v), 3), str(rec.get("event_date", "N/A")).strip())
        if coord_key in seen_coord_dates:
            continue
        if rid:
            seen_ids.add(rid)
        seen_coord_dates.add(coord_key)
        merged.append(rec)

    return merged


# --- Local CSV Storage Helpers (replacing Supabase) ---
ACOUSTIC_CSV_PATH = "data/acoustic_reports_rows.csv"
INVESTIGATOR_LOGS_CSV_PATH = "data/investigator_logs_rows.csv"
SAVED_SEARCHES_CSV_PATH = "data/saved_searches_rows.csv"

def _parse_bool(val):
    if isinstance(val, bool):
        return val
    if pd.isna(val):
        return False
    return str(val).strip().lower() in ("true", "1", "t", "yes")

def load_local_csv_records(path):
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        try:
            df = pd.read_csv(path, engine="python", on_bad_lines="skip")
        except Exception:
            return []
    records = []
    for _, row in df.iterrows():
        rec = {}
        for col in df.columns:
            val = row[col]
            rec[col] = None if pd.isna(val) else val
        records.append(rec)
    return records

def save_local_csv_records(path, records, default_columns):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not records:
        df = pd.DataFrame(columns=default_columns)
    else:
        df = pd.DataFrame(records)
        for col in default_columns:
            if col not in df.columns:
                df[col] = None
    df.to_csv(path, index=False)

@st.cache_data(ttl=3600, show_spinner=False)
def load_wind_turbines_for_sector(center_lat, center_lon, radius_mi):
    """Load wind turbines from local data/wind_turbines.csv (if present) or live USGS USWTDB API for the sector."""
    turbines = []
    local_candidates = ["data/wind_turbines.csv", "data/uswtdb.csv", "data/wind_turbines_rows.csv"]
    local_file = next((p for p in local_candidates if os.path.exists(p)), None)

    if local_file:
        try:
            df = pd.read_csv(local_file)
            lat_col = next((c for c in df.columns if c.lower() in ["ylat", "latitude", "lat"]), None)
            lon_col = next((c for c in df.columns if c.lower() in ["xlong", "longitude", "lon", "lng"]), None)
            name_col = next((c for c in df.columns if c.lower() in ["p_name", "project_name", "name", "facility_name"]), None)
            cap_col = next((c for c in df.columns if c.lower() in ["t_cap", "p_cap", "capacity_mw"]), None)
            if lat_col and lon_col:
                for _, row in df.iterrows():
                    t_lat, t_lon = row.get(lat_col), row.get(lon_col)
                    if pd.isna(t_lat) or pd.isna(t_lon):
                        continue
                    turbines.append({
                        "latitude": float(t_lat),
                        "longitude": float(t_lon),
                        "project_name": str(row.get(name_col, "Wind Facility")) if name_col and pd.notna(row.get(name_col)) else "Wind Facility",
                        "capacity": row.get(cap_col) if cap_col and pd.notna(row.get(cap_col)) else None,
                    })
                return turbines
        except Exception:
            pass

    deg_buf = (radius_mi + 15.0) / 69.0
    min_lat, max_lat = center_lat - deg_buf, center_lat + deg_buf
    min_lon, max_lon = center_lon - deg_buf, center_lon + deg_buf
    api_url = (
        "https://energy.usgs.gov/api/uswtdb/v1/turbines"
        f"?ylat=gte.{min_lat:.4f}&ylat=lte.{max_lat:.4f}"
        f"&xlong=gte.{min_lon:.4f}&xlong=lte.{max_lon:.4f}"
        "&select=case_id,p_name,ylat,xlong,t_cap,p_tnum&limit=5000"
    )
    try:
        resp = requests.get(api_url, timeout=8)
        if resp.status_code == 200:
            for item in resp.json():
                t_lat, t_lon = item.get("ylat"), item.get("xlong")
                if t_lat is not None and t_lon is not None:
                    turbines.append({
                        "latitude": float(t_lat),
                        "longitude": float(t_lon),
                        "project_name": str(item.get("p_name") or "Wind Facility"),
                        "capacity": item.get("t_cap"),
                    })
    except Exception:
        pass
    return turbines


raw_sightings_renner = load_renner_bfro_data()
raw_sightings_bfro_merged = merge_bfro_deduplicated(raw_sightings_bfro, raw_sightings_renner)
raw_sightings_john_green = load_john_green_data()
raw_sightings = raw_sightings_bfro_merged + raw_sightings_john_green
raw_lore = load_and_standardize_dataset("data/indigenous_lore.csv")
raw_news = load_and_standardize_dataset("data/press_archives.csv")
raw_camps = load_campsites_direct("data/campsites.csv")
raw_junk = load_junk_drawer_data()
all_junk_records = raw_junk

raw_researcher_archives = load_researcher_archives_data()
KRANTZ_PDF_URL = "https://raw.githubusercontent.com/MaxPowersPro/Bigfoot-gis-map-EXPERIMENTAL/main/data/krantz_finding_aid.pdf"

if "user_lat" not in st.session_state or "user_lon" not in st.session_state:
    device_loc = get_geolocation()
    if device_loc and "coords" in device_loc:
        st.session_state.user_lat = device_loc["coords"]["latitude"]
        st.session_state.user_lon = device_loc["coords"]["longitude"]
        st.session_state.location_name = "Detected Local Sector"
    else:
        st.session_state.user_lat = 41.4384
        st.session_state.user_lon = -123.7060
        st.session_state.location_name = "Bluff Creek, CA (Patterson-Gimlin Film Site)"

if "user_state" not in st.session_state:
    st.session_state.user_state = "California"
if "user_county" not in st.session_state:
    st.session_state.user_county = "Humboldt County"

if "pending_saved_search" in st.session_state:
    _pending = st.session_state.pop("pending_saved_search")
    st.session_state.user_lat = float(_pending["latitude"])
    st.session_state.user_lon = float(_pending["longitude"])
    st.session_state.location_name = _pending.get("location_name", "Loaded Search")
    st.session_state.radius_miles_key = int(_pending.get("radius_miles", 100))
    _layers_raw = _pending.get("layers")
    if isinstance(_layers_raw, str):
        try:
            _layers_raw = json.loads(_layers_raw)
        except Exception:
            _layers_raw = {}
    for _layer_key, _layer_val in (_layers_raw or {}).items():
        st.session_state[_layer_key] = bool(_layer_val)

lat = float(st.session_state.user_lat)
lon = float(st.session_state.user_lon)
loc_name = str(st.session_state.location_name)
active_state = str(st.session_state.user_state)
active_county = str(st.session_state.user_county)

try:
    st.image("image.png", use_container_width=True)
except Exception:
    try:
        st.image("header_banner.png", use_container_width=True)
    except Exception:
        st.title("Maxquest GIS")

st.caption("Site-Specific Spatial Map & Predictive Multi-Criteria Analysis Engine")

with st.expander("📱 How to Use Maxquest & Master Field Navigation Guide", expanded=False):
    st.markdown("### 🎓 App Navigation & Field Controls")
    col_g1, col_g2, col_g3 = st.columns(3)
    with col_g1:
        st.markdown("#### 📍 Searching & Device GPS")
        st.write("""
- **Target Search Area:** Type any city, county, or landmark in the sidebar search box to re-center the analysis map.
- **Device GPS:** Tap **📲 Device GPS** in the sidebar to lock onto your phone's live location in the field.
- **Field Radius:** Select a radius (25--500 miles) to set your operational search perimeter.
        """)
    with col_g2:
        st.markdown("#### 🗺️ Master Map Key")
        st.write("""
- **👣📜 Footprint Markers:** Blue = standard biological sighting. Purple = report text includes documented high-strangeness language (UFO, mystery lights, mind-speak, etc.) — a content flag, not a claim that anything paranormal occurred. Footprint vs. scroll icon shows BFRO vs. John Green historical source.
- **🚨 Red Dotted Rings:** Hot Zones where reports, wildlife density, cover, and water overlap.
- **🪹 Orange Dotted Rings:** Predictive Refuges — high inferred habitat quality with no direct sightings nearby (could mean it's genuinely quiet, or that reports aren't reaching outside databases).
- **🌲 Green Channels:** Larson transit corridors (≤20 miles) connecting nearby Hot Zones along natural terrain gaps.
- **🔊 Purple Marker & Wind Farm Clusters:** Infrasound sources & wind turbine clusters. Bold inner ring = where it can actually be *felt*; light outer ring = where it's still *detectable*. Full source details are in the Local Intel drawer below the map.
- **🏕️ Green Campgrounds:** Dispersed campsites and backcountry staging points (grouped into numbered clusters until zoomed in).
        """)
    with col_g3:
        st.markdown("#### ⚙️ Sidebar Layer Toggles")
        st.write("""
- Use the **Active Map Layers** in the sidebar to show or hide specific data overlays in real time.
- Turn layers off to declutter dense search sectors when analyzing high-density sighting clusters.
- **📝 Submitting a Field Log:** Enter a Researcher Name in the sidebar first, then use the "Submit Investigator Field Log" drawer near the bottom of the page. Full instructions are inside that drawer.
        """)
    st.markdown("---")

def apply_jitter(lat_val, lon_val, offset_seed=0):
    random.seed(int(lat_val * 1000) + int(lon_val * 1000) + offset_seed)
    return lat_val + random.uniform(-0.003, 0.003), lon_val + random.uniform(-0.003, 0.003)

def get_season(date_str):
    if not date_str or date_str == 'N/A':
        return 'Unknown'
    try:
        month = int(str(date_str).split('-')[1])
        if month in [12, 1, 2]: return '❄️ Winter'
        elif month in [3, 4, 5]: return '🌸 Spring'
        elif month in [6, 7, 8]: return '☀️ Summer'
        elif month in [9, 10, 11]: return '🍂 Autumn'
    except Exception:
        pass
    return 'Unknown'

def filter_urban(check_lat, check_lon):
    urban_bounds = [
        {"min_lat": 35.5, "max_lat": 35.7, "min_lon": -82.65, "max_lon": -82.45},
        {"min_lat": 27.8, "max_lat": 28.1, "min_lon": -82.55, "max_lon": -82.30},
        {"min_lat": 28.4, "max_lat": 28.65, "min_lon": -81.50, "max_lon": -81.20},
        {"min_lat": 38.0, "max_lat": 38.2, "min_lon": -84.6, "max_lon": -84.4},
    ]
    for b in urban_bounds:
        if b["min_lat"] <= check_lat <= b["max_lat"] and b["min_lon"] <= check_lon <= b["max_lon"]:
            return True
    return False

def haversine_miles(lat1, lon1, lat2, lon2):
    R = 3958.8
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def nutshell_popup(title_str, metric_str, cue_str="Click to pin full details in the drawer below"):
    """Builds a strict 3-line fixed-width popup so clicking a map feature never shifts or pans the map."""
    safe_title = html.escape(str(title_str))
    safe_metric = html.escape(str(metric_str))
    safe_cue = html.escape(str(cue_str))
    popup_html = (
        f"<div style='font-family:sans-serif; width:240px; max-height:130px; overflow-y:auto; font-size:12px; line-height:1.35;'>"
        f"<div style='font-weight:bold; font-size:12px; white-space:normal; overflow:hidden; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical;'>{safe_title}</div>"
        f"<div style='font-size:11px; color:#222; margin:2px 0;'>{safe_metric}</div>"
        f"<div style='font-size:10px; color:#666; font-style:italic;'>{safe_cue}</div>"
        f"</div>"
    )
    popup_obj = folium.Popup(popup_html, max_width=260, autoPan=False)
    popup_obj.card_html = popup_html
    return popup_obj

def convert_popups_to_hover_cards(folium_map):
    """Turn every click-popup on the map into a hover card (shows on hover, vanishes when the cursor moves away).
    The old tooltip text (the feature key) is kept inside the card so a click can still pin the full details."""
    def walk(el):
        kids = getattr(el, "_children", None)
        if not kids:
            return
        popup_key = next((k for k, c in kids.items() if isinstance(c, folium.Popup) and hasattr(c, "card_html")), None)
        tip_key = next((k for k, c in kids.items() if isinstance(c, folium.Tooltip)), None)
        if popup_key is not None:
            card = kids[popup_key].card_html
            key_text = kids[tip_key].text if tip_key is not None else ""
            del kids[popup_key]
            if tip_key is not None:
                del kids[tip_key]
            hidden_key = f"<span style='display:none'>{html.escape(str(key_text))}</span>" if key_text else ""
            el.add_child(folium.Tooltip(card.replace("<div style='", "<div style='white-space:normal; ", 1) + hidden_key, sticky=False))
        for child in list(kids.values()):
            walk(child)
    walk(folium_map)

INFRASOUND_TYPES = {
    "waterfall": {"label": "🌊 Waterfall / Hydrological", "cause": "High-volume water impact at waterfalls, rapids, or river spillways.", "freq_range": "3 – 15 Hz", "character": "Continuous rumble.", "felt_miles": 12, "travel_miles": 80, "effect": "Falls mostly in the vestibular resonance band (1-7 Hz) — dizziness, pressure headaches, and loss of balance are the most commonly reported effects within the felt zone."},
    "wind": {"label": "🌬️ Wind / Mountain Pass", "cause": "High-velocity wind funneling through narrow ridge gaps, saddles, or mountain passes.", "freq_range": "0.5 – 5 Hz", "character": "Continuous, weather- and pressure-system dependent.", "felt_miles": 8, "travel_miles": 55, "effect": "Sits at the low end of the vestibular band — dizziness and disorientation are most likely, especially during active frontal weather passing through the notch."},
    "manmade": {"label": "⚙️ Man-Made (Dam / Mine / Wind Farm)", "cause": "Dam spillway turbulence, wind-turbine blade-pass harmonics (0.5–12 Hz), or mine/quarry blasting.", "freq_range": "0.5 – 15 Hz", "character": "Dams/turbines: steady rhythmic hum. Mines/quarries: sharp, punctuated blast pulses.", "felt_miles": 8, "travel_miles": 60, "effect": "Wind turbine blade-pass harmonics and dam hum overlap the 7–12 Hz CNS alpha-wave band and can trigger unease, ear pressure, or dread within the felt zone."},
    "biological": {"label": "🦍 Biological", "cause": "Large thoracic resonance structures and specialized laryngeal folds in large-bodied animals producing sub-audible vocal bursts.", "freq_range": "8 – 18 Hz", "character": "Vocal burst, not continuous.", "felt_miles": 3, "travel_miles": 8, "effect": "Overlaps the human alpha-wave / 'being watched' band (7-12 Hz) most directly, but the felt zone is small since source amplitude is far below geological or man-made sources."},
}

RANGE_BASED_BIOLOGICAL_SPECIES = {
    "American Alligator": {
        "states": {
            "Texas", "Oklahoma", "Louisiana", "Arkansas", "Mississippi",
            "Alabama", "Georgia", "Florida", "South Carolina", "North Carolina",
        },
        "frequency": "16–25 Hz",
        "description": (
            "Male American alligators produce infrasound (16-25 Hz) during "
            "breeding-season bellows (roughly April-May); the sub-audible "
            "component makes water on their backs visibly 'dance' in Faraday "
            "wave patterns, felt from 50+ ft away. Documented by Kent Vliet "
            "(Univ. of Florida)."
        ),
        "citation": "Range: USFWS Federal Register (2021). Frequency: Vliet, Univ. of Florida.",
    },
    "Ruffed Grouse": {
        "states": {
            "Maine", "New Hampshire", "Vermont", "Massachusetts", "Connecticut",
            "New York", "Pennsylvania", "New Jersey",
            "Virginia", "West Virginia", "Ohio", "Maryland",
            "North Carolina", "Tennessee", "Kentucky", "Georgia",
            "Michigan", "Wisconsin", "Minnesota", "Illinois", "Indiana", "Iowa",
            "South Dakota", "North Dakota",
            "Montana", "Idaho", "Wyoming", "Utah", "Washington", "Oregon", "Alaska",
        },
        "frequency": "~45 Hz peak (partial true infrasound per Freeman 2012)",
        "description": (
            "Male ruffed grouse perform a wing-beat 'drumming' display during "
            "breeding season, striking the air up to 50 times in ~10 seconds "
            "fast enough to create a small sonic boom; often felt as much as "
            "heard. Peak frequency (~45 Hz, Garcia et al. 2012) sits just "
            "above the strict 20 Hz infrasound cutoff, but the display's "
            "energy extends into true infrasound (Freeman 2012)."
        ),
        "citation": "Range: Ruffed Grouse Society. Frequency: Garcia et al. 2012; Freeman 2012.",
    },
}

BIO_SPECIES_LISTEN_LINKS = {
    "Ruffed Grouse": "https://search.macaulaylibrary.org/catalog?taxonCode=rufgro",
}

def classify_infrasound_type(event_type_str):
    s = str(event_type_str).lower()
    if any(k in s for k in ["waterfall", "falls", "rapid", "hydro", "niagara", "snoqualmie"]):
        return "waterfall"
    if any(k in s for k in ["wind", "pass", "ridge", "saddle", "gap", "aeolian"]) and "turbine" not in s and "farm" not in s:
        return "wind"
    if any(k in s for k in ["dam", "mine", "quarry", "blast", "turbine", "wind farm"]):
        return "manmade"
    if any(k in s for k in ["biotic", "biological", "animal", "vocal", "call"]):
        return "biological"
    return None

def cluster_wind_turbines(turbines, cluster_radius_miles=3.5):
    """Group individual wind turbines into wind farm clusters and build one merged polygon per cluster."""
    if not turbines:
        return []
    pts = np.array([[t["latitude"], t["longitude"]] for t in turbines])
    n = len(pts)
    visited = np.zeros(n, dtype=bool)
    clusters = []

    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        member_indices = []
        while queue:
            curr = queue.pop(0)
            member_indices.append(curr)
            dlat = np.radians(pts[:, 0] - pts[curr, 0])
            dlon = np.radians(pts[:, 1] - pts[curr, 1])
            a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(pts[curr, 0])) * np.cos(np.radians(pts[:, 0])) * np.sin(dlon / 2) ** 2
            dists = 3958.8 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
            neighbors = np.where((~visited) & (dists <= cluster_radius_miles))[0]
            for nb in neighbors:
                visited[nb] = True
                queue.append(int(nb))

        members = [turbines[idx] for idx in member_indices]
        c_lat = float(np.mean([m["latitude"] for m in members]))
        c_lon = float(np.mean([m["longitude"] for m in members]))
        names = [m["project_name"] for m in members if m.get("project_name") and m["project_name"] != "Wind Facility"]
        farm_name = max(set(names), key=names.count) if names else "Wind Farm Cluster"

        buf_deg = 2.0 / 69.0
        buffered_shapes = [Point(m["longitude"], m["latitude"]).buffer(buf_deg, resolution=12) for m in members]
        merged_geom = unary_union(buffered_shapes)
        polygons_latlon = []
        if merged_geom.geom_type == "Polygon":
            polygons_latlon.append([[y, x] for x, y in merged_geom.exterior.coords])
        elif merged_geom.geom_type == "MultiPolygon":
            for poly in merged_geom.geoms:
                polygons_latlon.append([[y, x] for x, y in poly.exterior.coords])

        clusters.append({
            "name": farm_name,
            "turbine_count": len(members),
            "latitude": c_lat,
            "longitude": c_lon,
            "polygons_latlon": polygons_latlon,
            "felt_radius_miles": 6.0,
            "prop_radius_miles": 35.0,
        })
    return clusters

EVIDENCE_CATEGORIES = {
    "Tracks / Footprints": ["track", "footprint", "print", "cast"],
    "Vocalizations": ["whoop", "howl", "scream", "whistle", "vocal", "holler", "yell", "call"],
    "Tree Knocks": ["knock", "banging", "wood knock"],
    "Rock Throwing": ["rock", "stone", "thrown", "throw"],
    "Distinctive Odor": ["smell", "odor", "stench", "stink", "foul"],
}

def scan_evidence_patterns(sightings):
    results = {cat: [] for cat in EVIDENCE_CATEGORIES}
    for s in sightings:
        text = f"{s.get('title', '')} {s.get('summary', '')}".lower()
        season = get_season(s.get("event_date", "N/A"))
        for category, keywords in EVIDENCE_CATEGORIES.items():
            if any(kw in text for kw in keywords):
                results[category].append({"report": s, "season": season})
    return results

PARANORMAL_KEYWORDS = [
    "ufo", "mystery light", "orb", "telepath", "mind-speak", "mindspeak", "mind speak",
    "vanished", "disappeared without", "teleport", "portal", "shapeshift", "shape-shift",
    "glowing eyes", "no tracks after", "tracks stopped", "psychic",
    "shadow figure", "shadow person", "disembodied", "apparition", "interdimensional",
    "cloaked", "cloak", "shimmering", "predator-like", "invisible", "poltergeist",
    "time slip", "lost time", "missing time", "sixth sense", "astral",
]

SENSORY_DREAD_KEYWORDS = [
    "sense of dread", "overwhelming dread", "feeling of dread", "unexplained dread",
    "being watched", "feeling watched", "eyes on me", "heavy silence", "forest went quiet",
    "woods went quiet", "dead silent", "sudden silence", "hair stood up", "hair on my neck",
    "nausea", "nauseous", "dizzy", "dizziness", "vertigo", "ear pressure", "head pressure",
    "chest pressure", "vibration", "vibrating", "low hum", "sub-audible", "felt it in my chest",
    "peripheral shadow", "out of the corner of my eye", "panicked", "overwhelming fear",
    "paralyzed with fear", "couldn't move", "frozen in fear",
]

def scan_paranormal_content(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in PARANORMAL_KEYWORDS)

def scan_sensory_dread(text: str) -> list:
    low = text.lower()
    return [kw for kw in SENSORY_DREAD_KEYWORDS if kw in low]

def calculate_human_effort_factor(dist_to_road_miles: float, pop_density_sq_mi: float) -> float:
    safe_dist = max(0.01, dist_to_road_miles)
    pop_scalar = max(0.1, pop_density_sq_mi / 50.0)
    proximity_friction = 1.0 / (safe_dist + 0.1)
    effort_factor = pop_scalar * proximity_friction
    return round(effort_factor, 3)

def calculate_adjusted_evidence_weight(report_class: str, has_physical_evidence: bool, effort_factor: float, lore_boost: bool = False, k: float = 0.5) -> dict:
    if has_physical_evidence:
        base_weight = 3.0
    elif "Class A" in str(report_class) or "Historical Account" in str(report_class):
        base_weight = 1.5
    elif "Class B" in str(report_class):
        base_weight = 0.8
    else:
        base_weight = 0.3
    if lore_boost:
        base_weight += 0.25
    adjusted_weight = base_weight / (1.0 + (k * effort_factor))
    final_weight = max(0.1, min(4.0, adjusted_weight))
    return {
        "base_weight": base_weight,
        "effort_factor": effort_factor,
        "final_weight": round(final_weight, 2),
        "audit_explanation": f"Base ({base_weight}x) / (1 + {k} * Effort({effort_factor})) = {round(final_weight, 2)}x"
    }

def calculate_seasonal_cover_index(event_month: int, prop_evergreen: float, prop_deciduous: float, has_persistent_understory: bool = True) -> float:
    if 5 <= event_month <= 10:
        leaf_status = 1.0
    else:
        leaf_status = 0.20
    understory_bonus = 0.25 if has_persistent_understory else 0.0
    sc_m = prop_evergreen + (prop_deciduous * leaf_status) + understory_bonus
    return round(min(1.0, max(0.0, sc_m)), 2)

def calculate_environmental_suitability_index(sc_m: float, dist_to_water_miles: float, terrain_roughness_score: float, ungulate_biomass_score: float) -> float:
    water_score = 1.0 if dist_to_water_miles <= 0.5 else (0.7 if dist_to_water_miles <= 2.0 else 0.3)
    esi = (0.35 * sc_m) + (0.25 * water_score) + (0.20 * terrain_roughness_score) + (0.20 * ungulate_biomass_score)
    return round(min(1.0, max(0.0, esi)), 3)

def generate_gpx(target_lat, target_lon, loc_title, sightings, camps, audio, community_logs):
    gpx = ET.Element("gpx", version="1.1", creator="BigfootFieldPlatform", xmlns="http://www.topografix.com/GPX/1/1")
    wpt_target = ET.SubElement(gpx, "wpt", lat=str(target_lat), lon=str(target_lon))
    ET.SubElement(wpt_target, "name").text = f"TARGET: {loc_title}"
    ET.SubElement(wpt_target, "sym").text = "Cross-Hair"
    for s in sightings:
        wpt = ET.SubElement(gpx, "wpt", lat=str(s.get("latitude")), lon=str(s.get("longitude")))
        ET.SubElement(wpt, "name").text = f"Sighting: {s.get('title', 'BFRO Report')}"
        ET.SubElement(wpt, "desc").text = f"Date: {s.get('event_date', 'N/A')} | Summary: {s.get('summary', '')}"
        ET.SubElement(wpt, "sym").text = "Footprint"
    for c in camps:
        wpt = ET.SubElement(gpx, "wpt", lat=str(c.get("latitude")), lon=str(c.get("longitude")))
        ET.SubElement(wpt, "name").text = f"Camp: {c.get('name', 'Campsite')}"
        ET.SubElement(wpt, "sym").text = "Campground"
    for a in audio:
        wpt = ET.SubElement(gpx, "wpt", lat=str(a.get("latitude")), lon=str(a.get("longitude")))
        ET.SubElement(wpt, "name").text = f"Audio: {a.get('event_type', 'Infrasound Log')}"
        ET.SubElement(wpt, "desc").text = str(a.get('notes', '') or '')
        ET.SubElement(wpt, "sym").text = "Sound"
    for log in community_logs:
        wpt = ET.SubElement(gpx, "wpt", lat=str(log.get("latitude")), lon=str(log.get("longitude")))
        ET.SubElement(wpt, "name").text = f"Field Log: {log.get('observation_type', 'Unvetted Log')}"
        ET.SubElement(wpt, "desc").text = f"Facts: {log.get('physical_evidence_notes', '')} | Narrative: {log.get('field_narrative', '')}"
        ET.SubElement(wpt, "sym").text = "Pin"
    return ET.tostring(gpx, encoding="utf-8", method="xml")

def geocode_mapbox(query):
    token = st.secrets.get("MAPBOX_TOKEN", "")
    if not token:
        return None
    url = f"https://api.mapbox.com/geocoding/v5/mapbox.places/{requests.utils.quote(query)}.json"
    try:
        resp = requests.get(url, params={"access_token": token, "limit": 1, "types": "place,locality,address,district,region"}, timeout=5)
        if resp.status_code == 200 and resp.json().get("features"):
            feature = resp.json()["features"][0]
            center = feature["center"]
            place_name = feature.get("place_name", query)
            state, county = "Massachusetts", ""
            for ctx in feature.get("context", []):
                if "region" in ctx.get("id", ""): state = ctx.get("text", state)
                elif "district" in ctx.get("id", ""): county = ctx.get("text", county)
            return center[1], center[0], place_name, state, county
    except Exception:
        pass
    return None

with st.sidebar:
    st.header("⚙️ Field Controls")

    if "researcher_name" not in st.session_state:
        st.session_state.researcher_name = ""
    st.session_state.researcher_name = st.text_input(
        "🧑‍🔬 Researcher Name / Callsign",
        value=st.session_state.researcher_name,
        placeholder="e.g. Max P.",
        help="Type a name once per visit. It gets attached to anything you save below, so you can find your own Field Log entries and Saved Searches later. Not a password -- just a label."
    )
    researcher_name = st.session_state.researcher_name.strip()
    if not researcher_name:
        st.caption("⚠️ Enter a name above to save or view your own Field Log entries and Saved Searches.")

    if not st.secrets.get("MAPBOX_TOKEN", ""):
        st.caption("⚠️ No MAPBOX_TOKEN set in Secrets — area search won't work until this is added. Device GPS still works.")

    loc_search = st.text_input("📍 Target Search Area", value=loc_name)
    radius_miles = st.selectbox("Field Radius (Miles)", [25, 50, 100, 250, 500], index=2, key="radius_miles_key")
    deg_delta = radius_miles / 69.0

    col_s1, col_s2 = st.columns(2)
    if col_s1.button("🔎 Search Area", use_container_width=True) and loc_search:
        with st.spinner("Searching..."):
            res = geocode_mapbox(loc_search)
        if res:
            st.session_state.user_lat, st.session_state.user_lon, st.session_state.location_name, st.session_state.user_state, st.session_state.user_county = res
            st.rerun()
        else:
            st.warning("Search didn't return a result — check MAPBOX_TOKEN in Secrets, or try Device GPS instead.")

    if col_s2.button("📲 Device GPS", use_container_width=True):
        with st.spinner("Getting your location..."):
            loc_data = get_geolocation()
        if loc_data and "coords" in loc_data:
            st.session_state.user_lat = loc_data["coords"]["latitude"]
            st.session_state.user_lon = loc_data["coords"]["longitude"]
            st.session_state.location_name = "Device GPS"
            st.rerun()

    with st.expander("💾 Saved Searches"):
        st.caption("Save this exact location, radius, and layer setup under your name, or jump back to one you saved before (stored locally in data/saved_searches_rows.csv).")
        current_layers = {
            "layer_bfro": st.session_state.get("layer_bfro", True),
            "layer_lore": st.session_state.get("layer_lore", True),
            "layer_news": st.session_state.get("layer_news", True),
            "layer_hotspots": st.session_state.get("layer_hotspots", True),
            "layer_audio": st.session_state.get("layer_audio", True),
            "layer_turbines": st.session_state.get("layer_turbines", True),
            "layer_user_logs": st.session_state.get("layer_user_logs", True),
            "layer_camps": st.session_state.get("layer_camps", True),
        }

        all_saved_searches = load_local_csv_records(SAVED_SEARCHES_CSV_PATH)

        if not researcher_name:
            st.info("Enter a Researcher Name above to save or load searches.")
        else:
            save_label = st.text_input("Label for this search", value=loc_name, key="save_search_label")
            if st.button("Save This Search", use_container_width=True):
                try:
                    existing_ids = [int(s["id"]) for s in all_saved_searches if str(s.get("id", "")).isdigit()]
                    next_id = (max(existing_ids) + 1) if existing_ids else 1
                    all_saved_searches.append({
                        "id": next_id,
                        "created_at": datetime.now().isoformat(),
                        "researcher_name": researcher_name,
                        "label": save_label,
                        "location_name": loc_name,
                        "latitude": lat,
                        "longitude": lon,
                        "radius_miles": radius_miles,
                        "layers": json.dumps(current_layers),
                    })
                    save_local_csv_records(
                        SAVED_SEARCHES_CSV_PATH,
                        all_saved_searches,
                        ["id", "created_at", "researcher_name", "label", "location_name", "latitude", "longitude", "radius_miles", "layers"],
                    )
                    st.success(f"Saved: {save_label}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Couldn't save: {e}")

            st.markdown("---")
            my_searches_data = [
                s for s in all_saved_searches
                if str(s.get("researcher_name", "")).strip() == researcher_name
            ]

            if not my_searches_data:
                st.caption("No saved searches yet under this name.")
            else:
                search_labels = {f"{s.get('label', 'Untitled')} ({s.get('id')})": s for s in my_searches_data}
                chosen_label = st.selectbox("Your saved searches:", list(search_labels.keys()), key="load_search_select")
                col_j1, col_j2 = st.columns(2)
                if col_j1.button("Jump to this search", use_container_width=True):
                    saved = search_labels[chosen_label]
                    st.session_state.pending_saved_search = saved
                    st.rerun()
                if col_j2.button("🗑️ Delete", use_container_width=True):
                    saved = search_labels[chosen_label]
                    try:
                        updated_searches = [s for s in all_saved_searches if str(s.get("id")) != str(saved.get("id"))]
                        save_local_csv_records(
                            SAVED_SEARCHES_CSV_PATH,
                            updated_searches,
                            ["id", "created_at", "researcher_name", "label", "location_name", "latitude", "longitude", "radius_miles", "layers"],
                        )
                        st.success("Deleted.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Couldn't delete: {e}")

    st.markdown("---")
    st.subheader("🗺️ Active Map Layers")
    show_bfro = st.checkbox("1. 👣 Sightings (Dual Footprints)", value=True, key="layer_bfro")
    show_lore = st.checkbox("2. 🪶 Native American Lore Net", value=True, key="layer_lore")
    show_news = st.checkbox("3. 📰 Press Archives Net", value=True, key="layer_news")
    show_hotspots = st.checkbox("4. 🚨 Hot Zones, Refuges & The Larson Hypothesis", value=True, key="layer_hotspots")
    show_audio = st.checkbox("5. 🔊 Infrasound / Acoustic Masking", value=True, key="layer_audio")
    show_turbines = st.checkbox("6. 🌀 Wind Turbine Farm Clusters", value=True, key="layer_turbines")
    show_user_logs = st.checkbox("7. ⚠️ Community Field Logs", value=True, key="layer_user_logs")
    show_camps = st.checkbox("8. 🏕️ Camping & Access Points", value=True, key="layer_camps")

PARAM_DEFAULTS = {
    "param_hotzone_radius_mi": 15.0,
    "param_report_gap_mi": 10.0,
    "param_esi_threshold": 0.55,
    "param_corridor_max_mi": 20.0,
    "param_effort_k": 0.5,
}
for _pk, _pv in PARAM_DEFAULTS.items():
    if _pk not in st.session_state:
        st.session_state[_pk] = _pv

sightings_data, camps_data, audio_data, media_data, lore_data, user_logs_data = [], [], [], [], [], []
seasonal_breakdown = {}

if raw_sightings:
    for s in raw_sightings:
        s_lat, s_lon = s.get("latitude"), s.get("longitude")
        if s_lat is not None and s_lon is not None:
            if haversine_miles(lat, lon, float(s_lat), float(s_lon)) <= radius_miles:
                event_d_str = s.get('event_date', 'N/A')
                season = get_season(event_d_str)
                seasonal_breakdown[season] = seasonal_breakdown.get(season, 0) + 1
                try: ev_month = int(str(event_d_str).split('-')[1])
                except Exception: ev_month = 6

                s_dist_road = float(s.get("dist_to_road_miles", 0.4))
                s_pop_density = float(s.get("pop_density_sq_mi", 45.0))
                eff_factor = calculate_human_effort_factor(s_dist_road, s_pop_density)
                has_physical = bool(s.get("has_tracks") or s.get("has_hair") or s.get("has_physical_evidence"))
                class_rat = s.get("class_rating", "Class A")
                weight_dict = calculate_adjusted_evidence_weight(class_rat, has_physical, eff_factor, k=st.session_state.param_effort_k)
                s["effort_factor"] = eff_factor
                s["evidence_weight"] = weight_dict["final_weight"]
                s["base_weight"] = weight_dict["base_weight"]
                s["audit_explanation"] = weight_dict["audit_explanation"]

                sc_index = calculate_seasonal_cover_index(ev_month, 0.4, 0.5, True)
                if s.get("real_terrain_roughness") is not None:
                    terrain_input = s["real_terrain_roughness"]
                    s["terrain_data_source"] = "real (USGS elevation-derived)"
                else:
                    terrain_input = 0.6
                    s["terrain_data_source"] = "placeholder (not yet farmed for this report)"
                s["esi_score"] = calculate_environmental_suitability_index(sc_index, 0.3, terrain_input, 0.7)
                sightings_data.append(s)

all_lore_records = [item.get("metadata", item) for item in raw_lore] if raw_lore else []
all_press_records = [item.get("metadata", item) for item in raw_news] if raw_news else []

if raw_lore:
    for item in raw_lore:
        record = item.get("metadata", item)
        l_lat = float(record.get("latitude", lat))
        l_lon = float(record.get("longitude", lon))
        entry_radius = float(record.get("relevance_radius_miles", 100))
        if haversine_miles(lat, lon, l_lat, l_lon) <= entry_radius:
            lore_data.append(record)

if raw_news:
    for item in raw_news:
        record = item.get("metadata", item)
        m_lat = float(record.get("latitude", lat))
        m_lon = float(record.get("longitude", lon))
        entry_radius = float(record.get("relevance_radius_miles", 30))
        if haversine_miles(lat, lon, m_lat, m_lon) <= entry_radius:
            media_data.append(record)

if raw_camps:
    for record in raw_camps:
        c_lat = float(record["latitude"])
        c_lon = float(record["longitude"])
        if haversine_miles(lat, lon, c_lat, c_lon) <= radius_miles:
            camps_data.append(record)

raw_acoustic_records = load_local_csv_records(ACOUSTIC_CSV_PATH)
for a in raw_acoustic_records:
    if a.get("latitude") is None or a.get("longitude") is None:
        continue
    a_lat, a_lon = float(a["latitude"]), float(a["longitude"])
    e_type = a.get("event_type", "")
    itype = classify_infrasound_type(e_type)
    type_info = INFRASOUND_TYPES.get(itype)
    prop_radius = type_info["travel_miles"] if type_info else 45
    felt_radius = type_info["felt_miles"] if type_info else 8
    a["infrasound_type"] = itype
    a["prop_radius_miles"] = prop_radius
    a["felt_radius_miles"] = felt_radius
    dist_to_target = haversine_miles(lat, lon, a_lat, a_lon)
    a["dist_to_target"] = dist_to_target
    if dist_to_target <= (radius_miles + prop_radius):
        overlap_dist = (radius_miles + prop_radius) - dist_to_target
        a["coverage_pct"] = max(10, min(100, int((overlap_dist / (radius_miles * 2)) * 100)))
        a["is_offscreen"] = dist_to_target > radius_miles
        audio_data.append(a)

raw_sector_turbines = load_wind_turbines_for_sector(lat, lon, radius_miles)
sector_turbines_in_range = [
    t for t in raw_sector_turbines
    if haversine_miles(lat, lon, t["latitude"], t["longitude"]) <= radius_miles
]
wind_farm_clusters = cluster_wind_turbines(sector_turbines_in_range, cluster_radius_miles=3.5)

all_investigator_logs = load_local_csv_records(INVESTIGATOR_LOGS_CSV_PATH)
for log in all_investigator_logs:
    if log.get("latitude") is None or log.get("longitude") is None:
        continue
    is_public = _parse_bool(log.get("is_public"))
    is_mine = bool(researcher_name) and str(log.get("submitted_by", "")).strip() == researcher_name
    if not (is_public or is_mine):
        continue
    if haversine_miles(lat, lon, float(log["latitude"]), float(log["longitude"])) <= radius_miles:
        user_logs_data.append(log)

for s in sightings_data:
    full_text = f"{s.get('title', '')} {s.get('summary', '')}"
    s["is_anomalous"] = scan_paranormal_content(full_text)
    s["sensory_dread_hits"] = scan_sensory_dread(full_text)
    s["nearby_infrasound"] = None

    for a in audio_data:
        dist = haversine_miles(float(s["latitude"]), float(s["longitude"]), float(a["latitude"]), float(a["longitude"]))
        if dist <= a.get("felt_radius_miles", 8):
            itype_key = a.get("infrasound_type")
            type_meta = INFRASOUND_TYPES.get(itype_key, {})
            itype_label = type_meta.get("label", "an unclassified infrasound source")
            freq_str = type_meta.get("freq_range", "Unknown Hz")
            overlaps_ghost_band = itype_key in ["waterfall", "manmade", "biological"]
            s["nearby_infrasound"] = {
                "label": itype_label,
                "event_type": a.get("event_type", ""),
                "dist_miles": dist,
                "freq_range": freq_str,
                "overlaps_ghost_band": overlaps_ghost_band,
            }
            break

    if s["nearby_infrasound"] is None and wind_farm_clusters:
        for wf in wind_farm_clusters:
            dist_wf = haversine_miles(float(s["latitude"]), float(s["longitude"]), wf["latitude"], wf["longitude"])
            if dist_wf <= wf.get("felt_radius_miles", 6.0):
                s["nearby_infrasound"] = {
                    "label": f"🌀 Wind Farm ({wf['name']}, {wf['turbine_count']} turbines)",
                    "event_type": wf["name"],
                    "dist_miles": dist_wf,
                    "freq_range": "0.5 – 12 Hz (blade-pass harmonics)",
                    "overlaps_ghost_band": True,
                }
                break

applicable_bio_species = [
    (name, info) for name, info in RANGE_BASED_BIOLOGICAL_SPECIES.items()
    if active_state in info["states"]
]

st.markdown(f"""
<div style="background-color:#1e272c; color:white; padding:10px 14px; border-radius:6px; margin-bottom:12px; font-size:14px; border-left:4px solid #e74c3c;">
<b>📍 Active Sector Records ({loc_name} • {active_state}):</b> &nbsp;
👣 Sightings: <b><code>{len(sightings_data)}</code></b> &nbsp;|&nbsp;
🪶 Regional Lore: <b><code>{len(lore_data)}</code></b> &nbsp;|&nbsp;
📰 Press Archives: <b><code>{len(media_data)}</code></b> &nbsp;|&nbsp;
🔊 Infrasound Waves: <b><code>{len(audio_data) + len(wind_farm_clusters)}</code></b> &nbsp;|&nbsp;
🏕️ Campsites: <b><code>{len(camps_data)}</code></b> (of {len(raw_camps)} total)
</div>
""", unsafe_allow_html=True)

m = folium.Map(location=[lat, lon], zoom_start=8, tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", attr="OpenTopoMap")
folium.Circle(radius=radius_miles * 1609.34, location=[lat, lon], color="#e74c3c", weight=2, fill=True, fill_opacity=0.02).add_to(m)
folium.Marker(
    [lat, lon],
    popup=nutshell_popup(f"📍 TARGET CENTER", loc_name, f"Radius: {radius_miles} mi"),
    tooltip=f"TARGET|{loc_name}",
    icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
).add_to(m)

# Registry of full feature explanations keyed by coordinates & tooltip so clicking any marker pins its full details below
clickable_features = []

def register_feature(feat_lat, feat_lon, category, title, badge, body_lines, link_url=None, link_label=None):
    key = f"{category}|{round(float(feat_lat), 4)}|{round(float(feat_lon), 4)}|{title}"
    clickable_features.append({
        "key": key,
        "lat": float(feat_lat),
        "lon": float(feat_lon),
        "category": category,
        "title": title,
        "badge": badge,
        "body_lines": body_lines,
        "link_url": link_url,
        "link_label": link_label,
    })
    return key

if show_bfro and sightings_data:
    for s in sightings_data:
        j_lat, j_lon = apply_jitter(s["latitude"], s["longitude"], offset_seed=1)
        raw_summary = s.get("summary", "No transcript summary provided.")
        raw_id = str(s.get('report_id', s.get('id', ''))).strip()
        source_label = s.get("source", "BFRO")
        is_anomalous = s.get("is_anomalous", False)
        pin_color = "#8e44ad" if is_anomalous else "#2b78e4"
        source_icon = "👣" if "BFRO" in str(source_label) else "📜"

        detail_lines = [
            f"**Source:** {source_label} • **Class:** {s.get('class_rating', 'Class A')} • **Date:** {s.get('event_date', 'N/A')} • **Adjusted Weight:** {s.get('evidence_weight', 1.0)}x",
            f"**Summary:** {raw_summary}",
        ]
        if is_anomalous:
            detail_lines.append("👻 **Content flag (conjecture, not fact):** This report's text includes language associated with high-strangeness categories (UFOs, mystery lights, mind-speak, etc.).")
        dread_hits = s.get("sensory_dread_hits", [])
        if s.get("nearby_infrasound"):
            ni = s["nearby_infrasound"]
            band_tag = " [7–19 Hz Ghost/CNS Resonance Overlap]" if ni.get("overlaps_ghost_band") else f" [{ni.get('freq_range', '')}]"
            dread_txt = f" Report also mentions: *{', '.join(dread_hits[:3])}*." if dread_hits else ""
            detail_lines.append(f"🔊 **Natural explanation check:** Falls inside the felt zone of **{ni['label']}** ({ni['dist_miles']:.1f} mi away{band_tag}).{dread_txt}")
        elif dread_hits:
            detail_lines.append(f"🧠 **Sensory / Dread cues:** *{', '.join(dread_hits[:3])}* (check nearby unlogged wind, hydro, or turbine infrasound).")
        terrain_source = s.get("terrain_data_source", "placeholder (not yet farmed for this report)")
        detail_lines.append(f"**ESI Terrain Input:** {terrain_source}")

        direct_url = f"https://www.bfro.net/GDB/show_report.asp?id={raw_id}" if raw_id.isdigit() else None
        fkey = register_feature(
            j_lat, j_lon,
            category="Sighting Report",
            title=f"{source_icon} {s.get('title', 'Sighting Report')}",
            badge=f"{s.get('class_rating', 'Class A')} • Weight {s.get('evidence_weight', 1.0)}x",
            body_lines=detail_lines,
            link_url=direct_url,
            link_label=f"📄 Open Original BFRO Report #{raw_id}" if direct_url else None,
        )

        popup_obj = nutshell_popup(
            f"{source_icon} {s.get('title', 'Sighting Report')}",
            f"{s.get('class_rating', 'Class A')} • {s.get('event_date', 'N/A')} • {s.get('evidence_weight', 1.0)}x",
        )
        footprint_svg = f"""<svg width="18" height="18" viewBox="0 0 24 24" style="filter: drop-shadow(0 0 1px white);"><ellipse cx="12" cy="15" rx="4.2" ry="8.5" fill="{pin_color}"/><ellipse cx="7.5" cy="5" rx="1.3" ry="2.1" fill="{pin_color}"/><ellipse cx="10.5" cy="3.2" rx="1.4" ry="2.3" fill="{pin_color}"/><ellipse cx="13.7" cy="3.5" rx="1.3" ry="2.2" fill="{pin_color}"/><ellipse cx="16.5" cy="5" rx="1.2" ry="1.9" fill="{pin_color}"/><ellipse cx="18.7" cy="7.5" rx="1.0" ry="1.5" fill="{pin_color}"/></svg>"""
        folium.Marker(
            [j_lat, j_lon],
            popup=popup_obj,
            tooltip=fkey,
            icon=folium.DivIcon(html=footprint_svg, icon_size=(20, 20), icon_anchor=(10, 16)),
        ).add_to(m)

if show_camps and camps_data:
    camp_cluster = MarkerCluster(
        name="Campsites",
        options={"disableClusteringAtZoom": 11, "maxClusterRadius": 50},
    ).add_to(m)
    for c in camps_data:
        c_name = c.get("name", "Dispersed Campsite")
        c_type = c.get("type", "Primitive / Dispersed")
        c_notes = c.get("notes", "")
        c_lines = [
            f"**Category:** {c_type}",
            f"**Coordinates:** `{c['latitude']:.5f}, {c['longitude']:.5f}`",
        ]
        if c_notes:
            c_lines.append(f"**Field & Access Notes:** {c_notes}")
        fkey = register_feature(
            c["latitude"], c["longitude"],
            category="Campsite & Access Point",
            title=f"🏕️ {c_name}",
            badge=c_type,
            body_lines=c_lines,
        )
        c_popup = nutshell_popup(f"🏕️ {c_name}", c_type)
        folium.Marker(
            [c["latitude"], c["longitude"]],
            popup=c_popup,
            tooltip=fkey,
            icon=folium.Icon(color="green", icon="campground", prefix="fa"),
        ).add_to(camp_cluster)

if show_audio and audio_data:
    for a in audio_data:
        itype = a.get("infrasound_type")
        type_info = INFRASOUND_TYPES.get(itype)
        type_label = type_info["label"] if type_info else "❔ Unclassified Source"
        felt_mi = a.get("felt_radius_miles", 8)
        travel_mi = a["prop_radius_miles"]
        felt_m = felt_mi * 1609.34
        travel_m = travel_mi * 1609.34

        a_lines = [
            f"**Source Classification:** {type_label}",
            f"**Felt Zone:** ~{felt_mi} mi (inner dark ring) • **Detectable Range:** ~{travel_mi} mi (outer dashed ring)",
        ]
        if a.get("is_offscreen"):
            a_lines.append(f"⚠️ **Trans-Boundary Source:** Origin sits {int(a['dist_to_target'])} miles outside sector center ({a['coverage_pct']}% local footprint coverage).")
        if type_info:
            a_lines.append(f"**Frequency Band:** {type_info['freq_range']} • **Character:** {type_info['character']}")
            a_lines.append(f"**Physical Cause:** {type_info['cause']}")
            a_lines.append(f"**Physiological Effect:** {type_info['effect']}")
        if a.get("notes"):
            a_lines.append(f"**Field Notes:** {a.get('notes')}")

        fkey = register_feature(
            a["latitude"], a["longitude"],
            category="Infrasound Source",
            title=f"🔊 {a.get('event_type', 'Infrasound Source')}",
            badge=type_label,
            body_lines=a_lines,
        )
        a_popup = nutshell_popup(
            f"🔊 {a.get('event_type', 'Infrasound')}",
            f"Felt: ~{felt_mi} mi • Detectable: ~{travel_mi} mi",
        )
        if not a.get("is_offscreen"):
            folium.Marker(
                [a["latitude"], a["longitude"]],
                popup=a_popup,
                tooltip=fkey,
                icon=folium.Icon(color="purple", icon="volume-up", prefix="fa"),
            ).add_to(m)
        folium.Circle(
            radius=travel_m,
            location=[a["latitude"], a["longitude"]],
            color="#8e44ad",
            weight=1,
            dash_array="4, 6",
            fill=True,
            fill_color="#8e44ad",
            fill_opacity=0.04,
            popup=nutshell_popup(f"🔊 {a.get('event_type', 'Infrasound')} (Outer Range)", f"Detectable out to ~{travel_mi} mi"),
            tooltip=fkey,
        ).add_to(m)
        folium.Circle(
            radius=felt_m,
            location=[a["latitude"], a["longitude"]],
            color="#6c3483",
            weight=2,
            fill=True,
            fill_color="#8e44ad",
            fill_opacity=0.16,
            popup=nutshell_popup(f"🔊 {a.get('event_type', 'Infrasound')} (Felt Zone)", f"Human physiological felt zone (~{felt_mi} mi)"),
            tooltip=fkey,
        ).add_to(m)

if show_turbines and wind_farm_clusters:
    turbine_svg = """<svg width="16" height="16" viewBox="0 0 24 24" style="filter: drop-shadow(0 0 1.5px white);"><circle cx="12" cy="11" r="2.2" fill="#6c3483"/><path d="M12 11 L12 2 L14 9 Z" fill="#6c3483"/><path d="M12 11 L19.8 15.5 L12.7 13.5 Z" fill="#6c3483"/><path d="M12 11 L4.2 15.5 L11.3 13.5 Z" fill="#6c3483"/><rect x="11.2" y="13" width="1.6" height="9" fill="#6c3483"/></svg>"""
    for wf in wind_farm_clusters:
        wf_lines = [
            f"**Clustered Turbines:** {wf['turbine_count']} turbines centered at `{wf['latitude']:.4f}, {wf['longitude']:.4f}`",
            "**Frequency Band:** 0.5 – 12 Hz (blade-pass harmonics)",
            f"**Felt Zone Buffer:** ~{wf['felt_radius_miles']:.0f} miles (overlaps the 7–12 Hz CNS alpha-wave resonance band; can trigger unease, ear pressure, or dread).",
        ]
        fkey = register_feature(
            wf["latitude"], wf["longitude"],
            category="Wind Turbine Farm Cluster",
            title=f"🌀 {wf['name']}",
            badge=f"{wf['turbine_count']} Turbines",
            body_lines=wf_lines,
        )
        def make_wf_popup(_wf=wf):
            return nutshell_popup(
                f"🌀 {_wf['name']}",
                f"{_wf['turbine_count']} turbines • 0.5–12 Hz • ~{_wf['felt_radius_miles']:.0f} mi felt",
            )
        for poly_coords in wf["polygons_latlon"]:
            folium.Polygon(
                locations=poly_coords,
                color="#7d3c98",
                weight=1.5,
                fill=True,
                fill_color="#8e44ad",
                fill_opacity=0.18,
                popup=make_wf_popup(),
                tooltip=fkey,
            ).add_to(m)
        folium.Marker(
            [wf["latitude"], wf["longitude"]],
            popup=make_wf_popup(),
            tooltip=fkey,
            icon=folium.DivIcon(html=turbine_svg, icon_size=(16, 16), icon_anchor=(8, 8)),
        ).add_to(m)

if show_user_logs and user_logs_data:
    for ulog in user_logs_data:
        has_facts = bool(ulog.get('physical_evidence_notes'))
        u_lines = [f"**Observation Type:** {ulog.get('observation_type', 'Field Log')} • **Date:** {ulog.get('event_date', 'N/A')}"]
        if ulog.get("physical_evidence_notes"):
            u_lines.append(f"**Hard Physical Facts:** {ulog.get('physical_evidence_notes')}")
        if ulog.get("field_narrative"):
            u_lines.append(f"**Observer Conjecture & Narrative:** {ulog.get('field_narrative')}")
        fkey = register_feature(
            ulog["latitude"], ulog["longitude"],
            category="Community Field Log",
            title=f"📝 Field Log: {ulog.get('observation_type', 'Entry')}",
            badge="Verified Facts Logged" if has_facts else "Narrative Only",
            body_lines=u_lines,
        )
        log_popup = nutshell_popup(
            f"📝 {ulog.get('observation_type', 'Field Log')}",
            f"Date: {ulog.get('event_date', 'N/A')}",
        )
        folium.Marker(
            [ulog["latitude"], ulog["longitude"]],
            popup=log_popup,
            tooltip=fkey,
            icon=folium.Icon(color="green" if has_facts else "orange", icon="clipboard", prefix="fa"),
        ).add_to(m)

ground_truth_hubs, predictive_refuges = [], []
larson_corridor_count = 0
combined_evidence_points = [
    {"lat": float(s["latitude"]), "lon": float(s["longitude"]), "weight": float(s.get("evidence_weight", 1.0)), "esi": float(s.get("esi_score", 0.5))}
    for s in sightings_data if not filter_urban(float(s["latitude"]), float(s["longitude"]))
]

if show_hotspots and combined_evidence_points:
    coords_arr = np.array([[pt["lat"], pt["lon"]] for pt in combined_evidence_points])
    weights_arr = np.array([pt["weight"] for pt in combined_evidence_points])
    dist_matrix = np.sqrt(((coords_arr[:, np.newaxis, :] - coords_arr[np.newaxis, :, :]) ** 2).sum(axis=-1))
    visited = set()
    RADIUS_DEG = st.session_state.param_hotzone_radius_mi / 69.0

    for i, pt in enumerate(coords_arr):
        if i in visited: continue
        neighbors = np.where(dist_matrix[i] < RADIUS_DEG)[0]
        if len(neighbors) >= 1:
            ground_truth_hubs.append({
                "lat": np.average(coords_arr[neighbors, 0], weights=weights_arr[neighbors]),
                "lon": np.average(coords_arr[neighbors, 1], weights=weights_arr[neighbors]),
                "weight": float(np.sum(weights_arr[neighbors])),
                "count": len(neighbors)
            })
            visited.update(neighbors)

    for idx_h, hub in enumerate(ground_truth_hubs, start=1):
        fkey = register_feature(
            hub["lat"], hub["lon"],
            category="Hot Zone Cluster",
            title=f"🚨 Hot Zone #{idx_h}",
            badge=f"{hub['count']} Points • Weight {hub['weight']:.1f}x",
            body_lines=[
                f"**Center Coordinates:** `{hub['lat']:.4f}, {hub['lon']:.4f}`",
                f"**Cluster Strength:** {hub['count']} corroborating evidence points with a combined effort-adjusted weight of **{hub['weight']:.1f}x**.",
                "**What this means:** Combines sighting reports, historical press mentions, and cover/water/effort factors into a weighted density hub (urban zones excluded).",
            ],
        )
        folium.Circle(
            radius=8000 + (hub['weight'] * 1500),
            location=[hub['lat'], hub['lon']],
            color="#e74c3c",
            weight=2,
            dash_array="5, 8",
            fill=True,
            fill_color="#e74c3c",
            fill_opacity=0.15,
            popup=nutshell_popup(f"🚨 Hot Zone #{idx_h}", f"{hub['count']} points • Weight: {hub['weight']:.1f}x"),
            tooltip=fkey,
        ).add_to(m)

    predictive_refuges = []
    REPORT_GAP_DEG = st.session_state.param_report_gap_mi / 69.0
    ESI_PROXY_RADIUS_DEG = 0.6
    ESI_THRESHOLD = st.session_state.param_esi_threshold
    MIN_REFUGE_SEPARATION_DEG = 0.15

    if len(combined_evidence_points) >= 3:
        esi_arr = np.array([pt["esi"] for pt in combined_evidence_points])
        min_lat_g, max_lat_g = coords_arr[:, 0].min(), coords_arr[:, 0].max()
        min_lon_g, max_lon_g = coords_arr[:, 1].min(), coords_arr[:, 1].max()
        buffer_deg = 0.15
        grid_n = 16
        lat_grid = np.linspace(min_lat_g - buffer_deg, max_lat_g + buffer_deg, grid_n)
        lon_grid = np.linspace(min_lon_g - buffer_deg, max_lon_g + buffer_deg, grid_n)

        candidates = []
        for g_lat in lat_grid:
            for g_lon in lon_grid:
                if filter_urban(g_lat, g_lon):
                    continue
                dists_deg = np.sqrt((coords_arr[:, 0] - g_lat) ** 2 + (coords_arr[:, 1] - g_lon) ** 2)
                nearest_report_deg = float(np.min(dists_deg))
                if nearest_report_deg < REPORT_GAP_DEG:
                    continue
                in_radius = dists_deg <= ESI_PROXY_RADIUS_DEG
                if not np.any(in_radius):
                    continue
                idw_weights = 1.0 / (dists_deg[in_radius] + 0.02) ** 2
                esi_proxy = float(np.sum(idw_weights * esi_arr[in_radius]) / np.sum(idw_weights))
                if esi_proxy >= ESI_THRESHOLD:
                    candidates.append({"lat": g_lat, "lon": g_lon, "esi_proxy": esi_proxy, "gap_miles": nearest_report_deg * 69.0})

        candidates.sort(key=lambda c: c["esi_proxy"], reverse=True)
        for cand in candidates:
            too_close = any(
                np.sqrt((cand["lat"] - kept["lat"]) ** 2 + (cand["lon"] - kept["lon"]) ** 2) < MIN_REFUGE_SEPARATION_DEG
                for kept in predictive_refuges
            )
            if not too_close:
                predictive_refuges.append(cand)
            if len(predictive_refuges) >= 5:
                break

    for idx_r, ref in enumerate(predictive_refuges, start=1):
        fkey = register_feature(
            ref["lat"], ref["lon"],
            category="Predictive Refuge Zone",
            title=f"🪹 Predictive Refuge Zone #{idx_r}",
            badge=f"ESI Proxy {ref['esi_proxy']:.2f} • {ref['gap_miles']:.1f} mi gap",
            body_lines=[
                f"**Center Coordinates:** `{ref['lat']:.4f}, {ref['lon']:.4f}`",
                f"**ESI Proxy Score:** {ref['esi_proxy']:.2f} (inferred from nearby reports — not yet independent terrain/hydrology data)",
                f"**Nearest Direct Report:** {ref['gap_miles']:.1f} miles away",
                "**Interpretation:** High inferred habitat quality with no direct reports on file — could mean the pocket is genuinely quiet, or that local residents simply do not report sightings to outside databases (the Larson/Kentucky pattern).",
            ],
        )
        ref_popup = nutshell_popup(
            f"🪹 Predictive Refuge #{idx_r}",
            f"ESI: {ref['esi_proxy']:.2f} • {ref['gap_miles']:.1f} mi to report",
        )
        folium.Circle(
            radius=12000,
            location=[ref['lat'], ref['lon']],
            color="#d35400",
            weight=2,
            dash_array="8, 8",
            fill=True,
            fill_color="#e67e22",
            fill_opacity=0.18,
            popup=ref_popup,
            tooltip=fkey,
        ).add_to(m)

    LARSON_MAX_DEG = st.session_state.param_corridor_max_mi / 69.0
    if len(ground_truth_hubs) > 1:
        connected_pairs = set()
        for i in range(len(ground_truth_hubs)):
            h1 = ground_truth_hubs[i]
            dists = [(np.sqrt((h1["lat"] - ground_truth_hubs[j]["lat"]) ** 2 + (h1["lon"] - ground_truth_hubs[j]["lon"]) ** 2), j) for j in range(len(ground_truth_hubs)) if i != j]
            dists.sort()
            if dists and dists[0][0] < LARSON_MAX_DEG:
                j_near = dists[0][1]
                pair_key = tuple(sorted([i, j_near]))
                if pair_key not in connected_pairs:
                    connected_pairs.add(pair_key)
                    h2 = ground_truth_hubs[j_near]
                    mid_lat = (h1["lat"] + h2["lat"]) / 2.0
                    mid_lon = (h1["lon"] + h2["lon"]) / 2.0
                    corr_dist_mi = haversine_miles(h1["lat"], h1["lon"], h2["lat"], h2["lon"])
                    vec = np.array([h2["lon"] - h1["lon"], h2["lat"] - h1["lat"]])
                    perp = np.array([-vec[1], vec[0]]) / (np.linalg.norm(vec) + 1e-6) * 0.025
                    p1 = [h1["lat"] + perp[1], h1["lon"] + perp[0]]
                    p2 = [h2["lat"] + perp[1], h2["lon"] + perp[0]]
                    p3 = [h2["lat"] - perp[1], h2["lon"] - perp[0]]
                    p4 = [h1["lat"] - perp[1], h1["lon"] - perp[0]]
                    larson_corridor_count += 1
                    fkey = register_feature(
                        mid_lat, mid_lon,
                        category="Larson Transit Corridor",
                        title=f"🌲 Larson Transit Channel #{larson_corridor_count}",
                        badge=f"Length: {corr_dist_mi:.1f} mi",
                        body_lines=[
                            f"**Corridor Span:** {corr_dist_mi:.1f} miles (within the {st.session_state.param_corridor_max_mi:.0f}-mile home-range threshold)",
                            "**What this means:** Connects two nearby Hot Zones as connective transit tissue within a single home range rather than long-distance migration.",
                        ],
                    )
                    folium.Polygon(
                        locations=[p1, p2, p3, p4],
                        color="#27ae60",
                        weight=1.5,
                        fill=True,
                        fill_color="#27ae60",
                        fill_opacity=0.15,
                        popup=nutshell_popup(f"🌲 Larson Corridor #{larson_corridor_count}", f"Span: {corr_dist_mi:.1f} mi"),
                        tooltip=fkey,
                    ).add_to(m)

convert_popups_to_hover_cards(m)

map_state = st_folium(
    m,
    width="100%",
    height=500,
    key=f"map_{lat:.2f}_{lon:.2f}",
    returned_objects=["last_object_clicked", "last_object_clicked_tooltip"],
)

# Resolve clicked map feature into session_state so full details stay pinned in the drawer below
selected_feature = None
if map_state:
    clicked_tooltip = map_state.get("last_object_clicked_tooltip")
    clicked_coords = map_state.get("last_object_clicked")
    if clicked_tooltip:
        tip_text = html.unescape(str(clicked_tooltip))
        selected_feature = next((f for f in clickable_features if f["key"] in tip_text), None)
        if selected_feature is None:
            title_hits = [f for f in clickable_features if f["title"] in tip_text]
            if title_hits and clicked_coords:
                c_lat0 = float(clicked_coords.get("lat", 0)); c_lng0 = float(clicked_coords.get("lng", 0))
                selected_feature = min(title_hits, key=lambda f: haversine_miles(c_lat0, c_lng0, f["lat"], f["lon"]))
            elif title_hits:
                selected_feature = title_hits[0]
    if selected_feature is None and clicked_coords and clickable_features:
        c_lat = float(clicked_coords.get("lat", 0))
        c_lng = float(clicked_coords.get("lng", 0))
        nearest_feat = min(clickable_features, key=lambda f: haversine_miles(c_lat, c_lng, f["lat"], f["lon"]))
        if haversine_miles(c_lat, c_lng, nearest_feat["lat"], nearest_feat["lon"]) <= 15.0:
            selected_feature = nearest_feat

if selected_feature is not None:
    st.session_state["pinned_map_feature"] = selected_feature

# --- Biological infrasound range badge ---
if applicable_bio_species:
    bio_items_html = ""
    for name, info in applicable_bio_species:
        listen_link = BIO_SPECIES_LISTEN_LINKS.get(name)
        if listen_link:
            listen_html = f"<a href='{listen_link}' target='_blank' style='font-size:10px; color:#f4d03f; text-decoration:underline;'>🔊 Real recordings (Macaulay Library)</a><br>"
        else:
            listen_html = "<span style='font-size:9px; color:#bbb;'>🔊 Verified recording link not yet sourced.</span><br>"
        bio_items_html += (
            f"<div style='margin-bottom:6px;'><b>{name}</b> ({info['frequency']})<br>"
            f"<span style='font-size:11px;'>{info['description']}</span><br>"
            f"{listen_html}"
            f"<span style='font-size:9px; color:#ccc;'>{info['citation']}</span></div>"
        )
    st.markdown(f"""
    <details style="background:#8e44ad; color:white; border-radius:10px; padding:8px 14px; font-size:13px; margin-top:6px; max-width:420px;">
      <summary style="cursor:pointer; outline:none;">🔊 Biological Infrasound Present</summary>
      <div style="margin-top:8px; background:#3a2145; padding:10px; border-radius:8px;">
        {bio_items_html}
        <div style="font-size:10px; color:#ddd; margin-top:4px;">Range-based — this means the species is documented to occur somewhere in {active_state}, not a confirmed detection at this exact spot. Full breakdown in the Infrasound tab below.</div>
      </div>
    </details>
    """, unsafe_allow_html=True)

st.markdown("---")
with st.expander(f"📊 Integrated Regional Intelligence — Active Sector: {loc_name} ({active_state})", expanded=True):
    pinned = st.session_state.get("pinned_map_feature")
    if pinned:
        with st.container(border=True):
            pin_col1, pin_col2 = st.columns([5, 1])
            with pin_col1:
                st.markdown(f"### 📌 Selected Map Feature: {pinned['title']}")
                st.caption(f"{pinned['category']} • {pinned['badge']}")
            with pin_col2:
                if st.button("✖ Clear", key="clear_pinned_feature", use_container_width=True):
                    st.session_state.pop("pinned_map_feature", None)
                    st.rerun()
            for line in pinned.get("body_lines", []):
                st.write(line)
            if pinned.get("link_url") and pinned.get("link_label"):
                st.markdown(f"[{pinned['link_label']}]({pinned['link_url']})")
    else:
        st.info("💡 **Tip:** Click any icon, campsite, wind farm, infrasound ring, or Predictive Refuge Zone on the map above to pin its complete, unclipped details right here.")

    panel_tab1, panel_tab2, panel_tab3, panel_tab4 = st.tabs([
        "🚨 Hot Zones & Larson Hypothesis",
        "🔊 Infrasound Physics & Formula",
        "🦉 Bioacoustics",
        "🗂️ Regional Intel"
    ])

    with panel_tab1:
        st.markdown("### 📊 Live Sector Calculations")
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric(label="🚨 Hot Zones Found", value=len(ground_truth_hubs))
        with col_m2:
            st.metric(label="🪹 Predictive Refuges Found", value=len(predictive_refuges))
        with col_m3:
            st.metric(label="🌲 Larson Corridors Drawn", value=larson_corridor_count if show_hotspots else 0)

        st.markdown("---")
        col_hz, col_ref, col_lh = st.columns(3)
        with col_hz:
            st.markdown("### 🚨 Hot Zones")
            st.caption("Weighted density hubs — not just raw sighting locations.")
            st.write("""
- Combines sighting reports, historical press mentions, and cover/water/effort factors into one weighted score per point.
- Nearby weighted points cluster into a hub; the circle radius scales with total cluster weight.
- Urban zones are automatically excluded — large omnivores don't sustain themselves there.
            """)
        with col_ref:
            st.markdown("### 🪹 Predictive Refuge Zones")
            st.caption("Probable habitat with *no* direct sightings.")
            st.write("""
- A sighting marks where something was *seen*, not necessarily where it *lives* — a report gap can also mean a close-knit community that simply doesn't report to outsiders, not that nothing is there.
- Scans a grid across the sector; flags a pocket if it's >10 miles from any direct report **and** scores high on an ESI proxy inferred from nearby reports' habitat data.
- **Honest limitation:** the ESI proxy is inferred from nearby known reports, not independent terrain/hydrology data yet — that upgrade is on the data-farming list.
            """)
        with col_lh:
            st.markdown("### 🌲 The Larson Hypothesis")
            st.caption("Path-of-least-resistance transit, capped at 20 miles.")
            st.write("""
- Connects Hot Zones within 20 miles of each other — calibrated against a real field-observed corridor length, not an arbitrary number.
- Currently a straight-line geometric estimate. Real terrain-following path tracing (rivers, ridgelines, forest cover) needs land-cover/hydrology data we don't have hooked up yet.
- Kept distinct from the red zones on purpose — a corridor is a *route*, not a *habitat*.
            """)

        st.markdown("---")
        st.markdown("#### 🧮 Formula Transparency")
        st.latex(rf"W_{{\text{{adjusted}}}} = \frac{{W_{{\text{{base}}}}}}{{1.0 + ({st.session_state.param_effort_k} \times \text{{EffortFactor}})}}")
        st.caption(f"Current k = {st.session_state.param_effort_k} — adjustable in the Math & Science Drawer below.")
        st.caption("Effort Factor models human observer bias (population density ÷ distance to road) — the same correction wildlife census work applies to raw sighting counts, borrowed from black bear census methodology.")
        if sightings_data:
            with st.expander("See the calculation for a sample report in this sector"):
                sample = sightings_data[0]
                st.code(sample.get("audit_explanation", "No audit trail available for this record."))

    with panel_tab2:
        st.markdown(f"### 🔊 Infrasound Sources Logged In This Sector")
        st.caption(f"Site-specific — {loc_name} only. For general infrasound physics covering all source types, see the Research Library below.")

        if wind_farm_clusters:
            st.markdown(f"#### 🌀 Wind Turbine Farm Clusters ({len(wind_farm_clusters)} clusters, {len(sector_turbines_in_range)} turbines)")
            for wf in wind_farm_clusters:
                st.write(f"- **{wf['name']}** — {wf['turbine_count']} turbines clustered around `{wf['latitude']:.4f}, {wf['longitude']:.4f}` (0.5–12 Hz blade-pass harmonics, ~6 mi felt buffer)")
            st.markdown("---")

        if not audio_data:
            st.info("No non-biological point infrasound sources logged in this sector.")
        else:
            for a in audio_data:
                itype = a.get("infrasound_type")
                info = INFRASOUND_TYPES.get(itype)
                st.markdown(f"#### {info['label'] if info else '❔ Unclassified Source'} — {a.get('event_type', 'Unnamed Source')}")
                if a.get("is_offscreen"):
                    st.warning(f"⚠️ Origin sits {int(a['dist_to_target'])} miles outside this sector, but its footprint reaches in ({a['coverage_pct']}% local coverage).")
                if info:
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Frequency", info["freq_range"])
                    col2.metric("Felt Zone", f"~{a.get('felt_radius_miles', info['felt_miles'])} mi")
                    col3.metric("Detectable To", f"~{a.get('prop_radius_miles', info['travel_miles'])} mi")
                    st.write(f"**Cause:** {info['cause']}")
                    st.write(f"**Character:** {info['character']}")
                    st.caption(info["effect"])
                else:
                    st.caption("This source hasn't been matched to one of the four known categories yet — treat felt/travel distances as unverified until it's re-classified.")
                if a.get("notes"):
                    st.caption(f"Field notes: {a.get('notes')}")
                st.markdown("---")

            st.markdown("### 🎧 Field Tone Simulator")
            st.caption("Infrasound itself is below human hearing — this shifts a chosen frequency up into the audible range so you can hear a representation of it. Set it to a detected source's frequency to get a feel for what it might sound like pitch-shifted.")
            base_hz = st.slider("Select Base Frequency (Hz):", 0.5, 19.0, 8.5, 0.5, key="local_intel_hz_slider")
            audible_hz = base_hz * 16
            st.info(f"**Target Infrasound Frequency:** `{base_hz} Hz`  ➜  **Pitch-Shifted Audible Tone:** `{audible_hz:.1f} Hz`")
            t = np.linspace(0, 2.0, int(22050 * 2.0), False)
            tone = (0.5 * np.sin(2 * np.pi * audible_hz * t) * 32767).astype(np.int16).tobytes()
            buf = io.BytesIO()
            with wave.open(buf, 'wb') as wf_audio:
                wf_audio.setnchannels(1); wf_audio.setsampwidth(2); wf_audio.setframerate(22050); wf_audio.writeframes(tone)
            st.audio(buf.getvalue(), format="audio/wav")

        st.markdown("---")
        st.markdown("### 🦎🦗 Range-Based Biological Sources")
        st.caption(f"Unlike the site-specific sources above, these are real species whose documented range covers {active_state} broadly — not a confirmed detection at one exact spot.")
        if not applicable_bio_species:
            st.info(f"No vetted range-based biological infrasound species are documented in {active_state}.")
        else:
            for name, info in applicable_bio_species:
                st.markdown(f"#### 🦎 {name}")
                st.write(f"**Frequency:** {info['frequency']}")
                st.write(info["description"])
                listen_link = BIO_SPECIES_LISTEN_LINKS.get(name)
                if listen_link:
                    st.markdown(f"[🔊 Real recordings ({name})]({listen_link})")
                else:
                    st.caption("🔊 Verified recording link not yet sourced — flagged for the acoustic-fixes follow-up.")
                st.caption(f"Source: {info['citation']}")
                st.markdown("---")

    with panel_tab3:
        st.markdown(f"**Location:** {loc_name} (`{lat:.4f}, {lon:.4f}`)")
        st.caption("Local species whose calls or tracks are commonly misidentified as Bigfoot sightings or sounds.")
        st.write("""
- **Owls & Raptors:** Barred Owl (caterwauls, whoops), Great Horned Owl (deep hoots).
- **Canids & Predators:** Eastern Coyote (yip-harmonics), Red/Gray Fox (screams).
- **Mammals:** White-Tailed Deer (alarm snorts), Black Bear (guttural huffs, upright stance, human-like tracks when hind prints overlap front prints).
        """)
        macaulay_url = "https://www.macaulaylibrary.org/"
        xenocanto_url = f"https://xeno-canto.org/explore?query=lat:{lat}%20lon:{lon}"
        st.markdown(f"* [🔊 **Macaulay Library (Cornell Lab)**]({macaulay_url}) — search any of the species above by name")
        st.markdown(f"* [🌐 **Xeno-Canto Geographic Database**]({xenocanto_url}) — community-sourced calls for this area")

        st.markdown("---")
        st.markdown(f"#### 🦎🐦 Range-Based Infrasound Species ({active_state})")
        st.caption("These also show up in the Infrasound tab and the purple map badge — included here too, since they're exactly the kind of thing that gets misread as something stranger.")
        if not applicable_bio_species:
            st.info(f"No vetted range-based biological infrasound species are documented in {active_state}.")
        else:
            for name, info in applicable_bio_species:
                st.markdown(f"##### 🦎 {name}")
                st.write(f"**Frequency:** {info['frequency']}")
                st.write(info["description"])
                listen_link = BIO_SPECIES_LISTEN_LINKS.get(name)
                if listen_link:
                    st.markdown(f"[🔊 Real recordings ({name})]({listen_link})")
                else:
                    st.caption("🔊 Verified recording link not yet sourced — flagged for the acoustic-fixes follow-up.")
                st.caption(f"Source: {info['citation']}")
                st.markdown("---")

    with panel_tab4:
        c_lore, c_media, c_season = st.columns(3)
        with c_lore:
            st.markdown(f"#### 🪶 Regional Lore ({active_state})")
            if lore_data:
                for item in lore_data:
                    tribe = item.get('tribe_name', item.get('tribe', 'Indigenous Record'))
                    entity = item.get('entity_name', item.get('title', 'Entity'))
                    narrative = item.get('full_narrative', item.get('summary', ''))
                    st.write(f"**{tribe} — {entity}:**")
                    st.caption(f"> {narrative}")
            else:
                st.info(f"No recorded indigenous narratives specifically indexed for {active_state}.")
        with c_media:
            st.markdown(f"#### 📰 Press Archives ({active_state})")
            if media_data:
                for item in media_data:
                    title = item.get('title', item.get('headline', 'Archive'))
                    p_date = item.get('pub_date', item.get('event_date', 'Historical'))
                    text = item.get('full_text_transcript', item.get('summary', ''))
                    ref = item.get('article_url')
                    st.write(f"**{title} ({p_date})**")
                    st.caption(text[:150] + "..." if len(text) > 150 else text)
                    if len(text) > 150:
                        with st.expander("Read full article"):
                            st.write(text)
                            if ref:
                                st.markdown(f"[Source]({ref})")
            else:
                st.info(f"No press accounts indexed for {active_state}.")
        with c_season:
            st.markdown("#### 🍂 Seasonal Activity Breakdown")
            if seasonal_breakdown:
                for season_name, count in seasonal_breakdown.items():
                    st.write(f"**{season_name}:** {count} reports")
            else:
                st.info("No dated reports in this sector yet.")

with st.expander("🔬 Math & Science Drawer (Advanced)", expanded=False):
    st.caption("Every formula this app uses, why we're using it, and how it was calibrated. Science-based critique on their efficacy is welcome and will be considered.")

    ms_tab0, ms_tab1, ms_tab2 = st.tabs(["📖 The Formulas", "🧮 What-If Calculator", "⚙️ Model Assumptions"])

    with ms_tab0:
        st.caption("Every formula this app runs, in plain English — what it is, why we use it, where it's used, and what it can't do yet. Science-based critique on any of this is welcome and will be considered.")

        with st.expander("1️⃣ Observer Effort Factor", expanded=True):
            st.latex(r"\text{EffortFactor} = \left(\frac{\text{PopDensity}}{50}\right) \times \frac{1}{\text{DistToRoad} + 0.1}")
            st.write("""
            **In plain terms:** a single number estimating how *easy* it would be for an ordinary person to be standing in that spot to see and report something. **Population density** = people per square mile nearby. **Distance to road** = miles to the nearest road/trail. Busy + close to a road = a high number. Deep, roadless wilderness = a low number.
            """)
            st.write("**Why we use it:** more reports come from easy-to-access places simply because more people pass through them — not because the species is more common there. This is the same correction real wildlife census work (including black bear studies) applies to raw sighting counts.")
            st.write("**Where it's used:** feeds directly into the Effort-Adjusted Evidence Weight below. Try your own numbers in the What-If Calculator tab.")

        with st.expander("2️⃣ Effort-Adjusted Evidence Weight"):
            st.latex(rf"W_{{\text{{adjusted}}}} = \frac{{W_{{\text{{base}}}}}}{{1.0 + (k \times \text{{EffortFactor}})}}")
            st.write("""
            **In plain terms:** every report starts with a **Base Weight** — a starting score for how strong that report is *before* any correction: `3.0` if there's physical evidence (tracks, hair, a cast), `1.5` for a Class A report (a direct sighting), `0.8` for Class B (a sound or track, no visual), `0.3` for Class C (a secondhand story), plus a `+0.25` bonus if it's corroborated by nearby lore. **k** is how strongly we discount reports from easy-access areas (default `0.5`, adjustable). **EffortFactor** is the number from formula #1 above. The final result is capped between `0.1` and `4.0` so no single report can dominate or vanish entirely.
            """)
            st.write("**Why we use it:** pulls the accessibility bias back out — an identical report from deep wilderness ends up counting for more than one from a backyard.")
            st.write("**Where it's used:** this is the actual weight shown on every sighting popup, and it's what feeds the Hot Zone clustering below.")

        with st.expander("3️⃣ Seasonal Cover Index (SCₘ)"):
            st.latex(r"SC_m = \text{Prop}_{\text{evergreen}} + (\text{Prop}_{\text{deciduous}} \times \text{LeafStatus}) + \text{Bonus}_{\text{understory}}")
            st.write("""
            **In plain terms:** estimates how much visual/thermal concealment a spot's plant cover gives *in a given month*. Evergreen tree cover counts fully year-round. Deciduous (leaf-dropping) tree cover only counts fully when leaves are actually on the trees (roughly May–October); in winter it barely helps. A bonus is added for year-round dense understory like thickets or rhododendron.
            """)
            st.write("**Why we use it:** a spot that looks well-covered in a summer photo can be wide open in winter — this keeps the model honest about the season.")
            st.write("**Where it's used:** feeds into the Environmental Suitability Index below.")

        with st.expander("4️⃣ Environmental Suitability Index (ESI)"):
            st.latex(r"ESI = 0.35 \cdot SC_m + 0.25 \cdot \text{WaterScore} + 0.20 \cdot \text{TerrainRoughness} + 0.20 \cdot \text{UngulateBiomass}")
            st.write("""
            **In plain terms:** a single score from 0 to 1 estimating how good a *habitat* a spot is — combining cover (formula #3), how close it is to water, how rugged/inaccessible the terrain is, and how much prey/food (deer, etc.) is around. Calculated completely independently of whether anyone has ever reported anything there.
            """)
            st.write("**Why we use it:** a sighting only tells you where something was *seen*. ESI is the app's attempt to estimate where something *could live*, sightings or not — the core of the whole 'search where he should be, not just where he was' idea.")
            st.write("**Where it's used:** drives the Predictive Refuge Zone trigger (#6).")
            st.warning("**Honest limitation:** terrain roughness is now real, USGS elevation-derived data for reports that have been farmed (each sighting's popup shows which kind it got). Water proximity and prey biomass are still placeholder constants, not real per-location data — hooking those up is still on the data-farming list.")

        with st.expander("5️⃣ Hot Zone Clustering"):
            st.write("""
            **In plain terms:** groups nearby weighted reports into a single zone if they fall within a set distance of each other (default 15 miles, adjustable). The circle's size on the map scales with the *combined weight* of everything inside it — not just the raw count.
            """)
            st.write("**Why we use it:** a cluster of independently corroborating reports is more convincing than any single one; clustering shows visually where multiple data points agree.")
            st.write("**Where it's used:** the red dotted rings on the map.")

        with st.expander("6️⃣ Predictive Refuge Trigger"):
            st.write("""
            **In plain terms:** scans a grid across the search sector. Flags a spot as a possible refuge if it's far enough from any actual report (default 10 miles) **and** its inferred ESI — estimated from nearby *known* reports' habitat scores — is high enough (default 0.55).
            """)
            st.write("**Why we use it:** directly answers the Kentucky case a fellow researcher (Matt Larson) described — a quiet area surrounded by good habitat may be quiet because of human reporting behavior, not because nothing's there.")
            st.write("**Where it's used:** the orange dotted rings.")
            st.warning("**Honest limitation:** the ESI used here is inferred/interpolated from nearby reports, not independently measured terrain data yet. Every refuge popup says so.")

        with st.expander("7️⃣ Larson Corridor Connection"):
            st.write("""
            **In plain terms:** draws a straight connecting line between two Hot Zones if they're within a set distance of each other (default 20 miles — calibrated against a real, Google-Maps-verified corridor a researcher described in Florida).
            """)
            st.write("**Why we use it:** models a plausible travel path between two good habitat areas, framed as connective tissue *within* a home range rather than migration between separate populations.")
            st.write("**Where it's used:** the green corridor lines.")
            st.warning("**Honest limitation:** this is a straight-line geometric guess, not a terrain-following path yet — real path-tracing needs land-cover/hydrology data we don't have hooked up.")

        with st.expander("8️⃣ Infrasound Felt/Travel Distances"):
            st.write("**In plain terms:** for each of 4 known source types (waterfall, wind/mountain pass, man-made dam/mine/wind farm, biological), a rough distance where the source is still *physically detectable* vs. a tighter distance where a person would actually *feel* an effect.")
            st.write("**Why we use it — and what it's NOT for:** this is deliberately kept OUT of the positive evidence model. It never adds weight toward 'Bigfoot is here.' Its only job is the opposite — a debunking check, so a researcher can see a natural physiological explanation is plausible before assuming something esoteric.")
            st.write("**Where it's used:** the purple infrasound rings and wind farm cluster shapes on the map, and the natural-explanation note on any sighting that falls inside a felt zone.")

    with ms_tab1:
        st.markdown("### Effort-Adjusted Evidence Weight — try your own numbers")
        st.caption("This does NOT change the live map — it's a sandbox so you can see exactly how the formula behaves before trusting it.")
        wi_col1, wi_col2 = st.columns(2)
        with wi_col1:
            wi_dist_road = st.slider("Distance to nearest road (mi)", 0.05, 20.0, 0.4, 0.05, key="wi_dist_road")
            wi_pop_density = st.slider("Population density (people/sq mi)", 0.0, 500.0, 45.0, 5.0, key="wi_pop_density")
            wi_class = st.selectbox("Report class", ["Class A", "Class B", "Class C"], key="wi_class")
        with wi_col2:
            wi_physical = st.checkbox("Has physical evidence (tracks/hair/cast)", key="wi_physical")
            wi_lore = st.checkbox("Corroborated by nearby lore", key="wi_lore")
            wi_month = st.slider("Month (for Seasonal Cover Index)", 1, 12, 7, key="wi_month")

        wi_effort = calculate_human_effort_factor(wi_dist_road, wi_pop_density)
        wi_weight = calculate_adjusted_evidence_weight(wi_class, wi_physical, wi_effort, lore_boost=wi_lore, k=st.session_state.param_effort_k)
        wi_sc = calculate_seasonal_cover_index(wi_month, 0.4, 0.5, True)
        wi_esi = calculate_environmental_suitability_index(wi_sc, 0.3, 0.6, 0.7)

        wr1, wr2, wr3 = st.columns(3)
        wr1.metric("Effort Factor", wi_effort)
        wr2.metric("Adjusted Weight", f"{wi_weight['final_weight']}x")
        wr3.metric("Seasonal ESI", wi_esi)
        st.code(wi_weight["audit_explanation"])

    with ms_tab2:
        st.markdown("### Live Model Assumptions")
        st.caption("These sliders change what the map actually draws, right now, for this session. Move one, then scroll back up to see the effect.")

        st.session_state.param_hotzone_radius_mi = st.slider(
            "Hot Zone clustering radius (mi)", 3.0, 40.0, st.session_state.param_hotzone_radius_mi, 1.0,
            help="How close two reports need to be to count as the same cluster. Default 15 mi — a working guess, not a measured constant."
        )
        st.session_state.param_report_gap_mi = st.slider(
            "Predictive Refuge — min. distance from any report (mi)", 3.0, 30.0, st.session_state.param_report_gap_mi, 1.0,
            help="How far a spot must sit from the nearest direct report before it can be flagged as a 'quiet pocket.' Default 10 mi."
        )
        st.session_state.param_esi_threshold = st.slider(
            "Predictive Refuge — min. ESI proxy score", 0.30, 0.90, st.session_state.param_esi_threshold, 0.05,
            help="How strong the inferred habitat quality has to be before flagging a refuge. Default 0.55."
        )
        st.session_state.param_corridor_max_mi = st.slider(
            "Larson corridor — max distance between Hot Zones (mi)", 5.0, 60.0, st.session_state.param_corridor_max_mi, 5.0,
            help="Calibrated against Matt Larson's real ~20-mile Florida corridor. Not a proven upper bound for the species."
        )
        st.session_state.param_effort_k = st.slider(
            "Effort-weighting strength (k)", 0.0, 2.0, st.session_state.param_effort_k, 0.1,
            help="How aggressively high-access reports get down-weighted. Default 0.5."
        )

        st.markdown("---")
        col_reset, col_export, col_import = st.columns(3)
        with col_reset:
            if st.button("↩️ Reset to Defaults", use_container_width=True):
                for _pk, _pv in PARAM_DEFAULTS.items():
                    st.session_state[_pk] = _pv
                st.rerun()
        with col_export:
            settings_json = json.dumps({k: st.session_state[k] for k in PARAM_DEFAULTS}, indent=2)
            st.download_button("💾 Download My Settings", data=settings_json, file_name="maxquest_model_settings.json", mime="application/json", use_container_width=True)
        with col_import:
            uploaded_settings = st.file_uploader("📤 Load Settings", type="json", key="settings_uploader", label_visibility="collapsed")
            if uploaded_settings is not None:
                try:
                    loaded = json.load(uploaded_settings)
                    for pk in PARAM_DEFAULTS:
                        if pk in loaded:
                            st.session_state[pk] = float(loaded[pk])
                    st.success("Settings loaded — scroll up to see the updated map.")
                except Exception as e:
                    st.error(f"Couldn't read that file: {e}")

        st.caption("Search areas are saveable/shareable via the Saved Searches section in the sidebar.")

with st.expander("🔍 Evidence Pattern Scanner (Advanced)", expanded=False):
    st.caption(f"Scans every sighting in this sector ({loc_name}) for recurring behavioral evidence — pure keyword matching against report text, shown with a seasonal breakdown. Not a claim about what happened, just what gets mentioned and when.")

    if not sightings_data:
        st.info("No sightings in this sector to scan yet.")
    else:
        evidence_results = scan_evidence_patterns(sightings_data)
        total = len(sightings_data)

        woo_reports = [s for s in sightings_data if s.get("is_anomalous")]
        dread_reports = [s for s in sightings_data if s.get("sensory_dread_hits")]
        infra_overlap_reports = [
            s for s in sightings_data
            if (s.get("is_anomalous") or s.get("sensory_dread_hits")) and s.get("nearby_infrasound")
        ]

        st.markdown("#### 🧠 High-Strangeness & Sensory Dread vs. Infrasound Cross-Check")
        c_w1, c_w2, c_w3 = st.columns(3)
        c_w1.metric("👻 High-Strangeness Text", f"{len(woo_reports)} / {total}")
        c_w2.metric("😰 Sensory Dread / Silence Cues", f"{len(dread_reports)} / {total}")
        c_w3.metric("🔊 Inside Infrasound Felt Zone", f"{len(infra_overlap_reports)}")

        if infra_overlap_reports:
            with st.expander(f"🔊 View {len(infra_overlap_reports)} High-Strangeness / Dread Reports Inside Active Felt Zones"):
                for r in infra_overlap_reports:
                    ni = r["nearby_infrasound"]
                    cues = ", ".join(r.get("sensory_dread_hits", [])[:4]) or "high-strangeness text flag"
                    st.write(
                        f"- **{r.get('title', 'Untitled')}** ({r.get('event_date', 'N/A')}) — "
                        f"Cues: *{cues}* | **{ni['dist_miles']:.1f} mi** from {ni['label']} ({ni.get('freq_range', '')})"
                    )
        st.markdown("---")

        for category, matches in evidence_results.items():
            count = len(matches)
            pct = (count / total * 100) if total else 0
            with st.expander(f"{category}: {count} of {total} reports ({pct:.0f}%)"):
                if count == 0:
                    st.caption("No matches in this sector.")
                else:
                    season_counts = {}
                    for m_item in matches:
                        season_counts[m_item["season"]] = season_counts.get(m_item["season"], 0) + 1
                    season_line = " | ".join(f"{s}: {c}" for s, c in season_counts.items())
                    st.write(f"**By season:** {season_line}")
                    st.caption("Time-of-day breakdown isn't available yet — BFRO's export doesn't include it, and it needs a small addition to the John Green data pass. On the list.")
                    st.markdown("**Matching reports:**")
                    for m_item in matches[:10]:
                        r = m_item["report"]
                        st.write(f"- {r.get('title', 'Untitled')} ({r.get('event_date', 'N/A')}, {m_item['season']}) — *{r.get('source', 'BFRO')}*")
                    if count > 10:
                        st.caption(f"...and {count - 10} more.")

with st.expander("📚 Curated Research Library & Cross-Cultural Pattern Engine", expanded=False):
    st.caption("Nationwide ethnographic archives, historical media scans, comparative primate biology, and behavioral search toolsets.")
    lib_choice = st.radio(
        "Select Vault Section:",
        ["🪶 Indigenous Ethnographic Lore", "📰 Historical Press Archives", "🐒 Comparative Primate Biology & Morphology", "🔊 Infrasound Physics", "👣📜 Sightings & Historical Accounts", "🔬 Researcher Archives", "🔬📋 Field Science"],
        horizontal=True
    )
    st.markdown("---")

    if "Lore" in lib_choice:
        st.subheader("🪶 Indigenous Ethnographic Lore & Local Tribal Finder")
        lore_view = st.radio("View:", ["🔍 Search", "📖 Browse A-Z", "🗂️ Browse by Category", "🔗 Shared Traits"], horizontal=True, key="lore_view_mode")

        def categorize_lore_entity(item):
            text = f"{item.get('entity_nature', '')} {item.get('entity_name', '')}".lower()
            if "not yet independently verified" in text or "carried over" in text:
                return "❔ Carried Over — Not Yet Independently Verified"
            if "trickster" in text or "little people" in text:
                return "🧚 Small Trickster / Little People Spirits"
            if "stone" in text or "stonish" in text:
                return "🪨 Stone Giants"
            if "malevolent" in text or "ogre" in text:
                return "👹 Malevolent Giants / Ogres"
            if "primordial" in text or "myth-time" in text:
                return "⚡ Primordial Myth-Time Monsters (already defeated in origin stories)"
            if "culture-hero" in text:
                return "🌟 Benevolent Culture-Hero Giants"
            if "guardian" in text or "wildman" in text:
                return "🦍 Giant Wildman / Guardian Figures"
            return "🗂️ Other"

        def render_lore_entry(item):
            tribe = item.get('tribe_name', item.get('tribe', 'Indigenous Record'))
            entity = item.get('entity_name', item.get('title', 'Entity'))
            narrative = item.get('full_narrative', item.get('summary', ''))
            nature = item.get('entity_nature', '')
            status = item.get('verification_status', '')
            st.markdown(f"### 🪶 {tribe} — *{entity}*")
            if nature and str(nature) != "nan":
                st.caption(f"**Nature:** {nature}")
            st.caption(f"> {narrative}")
            if status and str(status) != "nan":
                st.caption(f"_Status: {status}_")
            ref = item.get('reference_url')
            if ref and str(ref) != "nan":
                st.markdown(f"[Source]({ref})")
            st.markdown("---")

        if lore_view == "🔍 Search":
            search_lore_term = st.text_input("🔍 Search Lore (e.g., Wampanoag, Maushop, Pukwudgie, Sasquatch, Wood Knock):", key="lore_search_box")
            filtered_lore = all_lore_records
            if search_lore_term:
                filtered_lore = [item for item in all_lore_records if search_lore_term.lower() in str(item).lower()]
            st.write(f"Displaying **{len(filtered_lore)}** ethnographic records (searching the full nationwide database, not just this sector):")
            for item in filtered_lore:
                render_lore_entry(item)

        elif lore_view == "📖 Browse A-Z":
            tribes_sorted = sorted(set(item.get('tribe_name', 'Unknown') for item in all_lore_records))
            selected_tribe = st.selectbox("Jump to tribe:", ["All tribes"] + tribes_sorted, key="lore_az_select")
            display_list = all_lore_records if selected_tribe == "All tribes" else [i for i in all_lore_records if i.get('tribe_name') == selected_tribe]
            for item in sorted(display_list, key=lambda x: str(x.get('tribe_name', ''))):
                render_lore_entry(item)

        elif lore_view == "🗂️ Browse by Category":
            categories = {}
            for item in all_lore_records:
                cat = categorize_lore_entity(item)
                categories.setdefault(cat, []).append(item)
            st.caption("Categories are derived from each entity's own documented nature, not guessed at click-time.")
            for cat_name in sorted(categories.keys()):
                items = categories[cat_name]
                with st.expander(f"{cat_name} ({len(items)})"):
                    for item in items:
                        render_lore_entry(item)

        elif lore_view == "🔗 Shared Traits":
            st.caption("Cross-referencing physical and paranormal indicators across every entity — pure text matching, showing where traits recur across otherwise unrelated cultures.")
            trait_keywords = {
                "Giant stature": ["giant", "immense size", "larger than"],
                "Hairy / fur-covered": ["hair", "hairy", "fur"],
                "Rock/stone throwing or stone-skinned": ["rock", "stone"],
                "Cannibalistic": ["cannibal"],
                "Telepathy / mind control": ["telepath", "mind", "read"],
                "Shapeshifting": ["shapeshift", "transform"],
                "Large footprints": ["footprint", "impression"],
            }
            trait_matches = {trait: [] for trait in trait_keywords}
            for item in all_lore_records:
                combined = f"{item.get('physical_indicators', '')} {item.get('paranormal_indicators', '')} {item.get('full_narrative', '')} {item.get('entity_nature', '')}".lower()
                for trait, keywords in trait_keywords.items():
                    if any(kw in combined for kw in keywords):
                        trait_matches[trait].append(f"{item.get('tribe_name', '')} — {item.get('entity_name', '')}")
            for trait, matches in trait_matches.items():
                if matches:
                    with st.expander(f"{trait} ({len(matches)} entities)"):
                        for m_txt in matches:
                            st.write(f"- {m_txt}")

    elif "Press" in lib_choice:
        st.subheader("📰 Historical Press Archives & Media Scans")
        press_view = st.radio("View:", ["🔍 Search", "📅 Browse Chronologically", "🗺️ Browse by State"], horizontal=True, key="press_view_mode")

        def render_press_entry(item):
            title = item.get('title', item.get('headline', 'Article'))
            p_date = item.get('pub_date', item.get('event_date', 'Historical'))
            pub = item.get('publication_name', item.get('source', ''))
            text = item.get('full_text_transcript', item.get('summary', ''))
            status = item.get('verification_status', '')
            st.markdown(f"### {title} ({p_date})")
            if pub:
                st.caption(f"**Publication:** {pub}")
            st.info(text)
            if status:
                st.caption(f"_Status: {status}_")
            ref = item.get('article_url')
            if ref:
                st.markdown(f"[Source]({ref})")
            st.markdown("---")

        if press_view == "🔍 Search":
            search_press_term = st.text_input("🔍 Search News Archives (e.g., Whitehall, Tracks, Ravine, Hunter):", key="press_search_box")
            filtered_press = all_press_records
            if search_press_term:
                filtered_press = [item for item in all_press_records if search_press_term.lower() in str(item).lower()]
            st.write(f"Displaying **{len(filtered_press)}** newspaper archives (searching the full nationwide database, not just this sector):")
            for item in filtered_press:
                render_press_entry(item)

        elif press_view == "📅 Browse Chronologically":
            def sort_key(item):
                return str(item.get('pub_date', ''))
            for item in sorted(all_press_records, key=sort_key):
                render_press_entry(item)

        elif press_view == "🗺️ Browse by State":
            states_sorted = sorted(set(str(item.get('state', 'Unknown')) for item in all_press_records))
            selected_state = st.selectbox("Jump to state:", ["All states"] + states_sorted, key="press_state_select")
            display_list = all_press_records if selected_state == "All states" else [i for i in all_press_records if str(i.get('state', '')) == selected_state]
            for item in display_list:
                render_press_entry(item)

    elif "Primate" in lib_choice or "Biology" in lib_choice:
        st.subheader("🐒 Comparative Primate & Hominid Biology Vault")
        p_tab1, p_tab2, p_tab3, p_tab4 = st.tabs(["📐 Footprint & Gait Mechanics", "🔊 Vocalization & Vocal Tracts", "🦴 Sagittal Crest & Skull Anatomy", "🗺️ Home Range & Movement Ecology"])
        with p_tab1:
            st.markdown("#### Foot Structure: Human vs. Gorilla vs. Sasquatch Casts")
            st.write("""
- **Mid-Tarsal Break:** Human feet feature a rigid longitudinal arch. Great apes have a flexible mid-tarsal joint. Casts attributed to Sasquatch frequently show a double pressure ridge indicative of a flexible mid-tarsal region under high body mass.
- **Dermal Ridges:** Friction skin ridge comparisons showing non-human flow patterns.
            """)
        with p_tab2:
            st.markdown("#### Vocal Tract Morphology & Infrasound Capabilities")
            st.write("""
- **Laryngeal Sacs:** Great apes possess air sacs branching off the larynx for deep, low-frequency calls.
- **Formant Frequencies:** Field recordings indicate vocal tract lengths exceeding average human adult males, corresponding to lower fundamental frequencies.
            """)
        with p_tab3:
            st.markdown("#### Sagittal Crest & Masticatory Muscles")
            st.write("""
- **Sagittal Crest:** Bone ridge along the skull top, prominent in male gorillas, for temporalis jaw muscle attachment.
- **Conical Skull Descriptions:** Field accounts describe a peaked head shape, consistent with a strong sagittal crest.
            """)
        with p_tab4:
            st.markdown("#### How Much Space Would a Large-Bodied Primate Actually Need?")
            st.write("A key finding shapes how this app models zones and corridors: **none of the great apes truly migrate.** All three keep a stable home range reused for years, not a seasonal migratory route like caribou or songbirds.")
            st.table({
                "Species": ["Gorilla", "Chimpanzee", "Orangutan (male / female)", "Black bear (male / female)"],
                "Typical home range": ["~9-16 sq mi", "~7-40 sq mi (up to ~77 in savanna)", "up to ~15 sq mi / ~0.2-3.5 sq mi", "~10-100+ sq mi / ~2.5-25 sq mi"],
                "Movement pattern": ["Stationary core, <1 mi/day", "Stable, aggressively defended", "Non-territorial, overlapping, males roam within a fixed area", "Stable range with real seasonal shifts chasing food"],
            })
            st.write("""
- **Working model implication:** given a hypothesized body size larger than a gorilla and likely higher caloric needs (especially in temperate climates with real winters), a home range on the larger end of the black bear scale — or larger — is the most defensible working assumption.
- **What this means for corridors:** a Larson Hypothesis corridor most plausibly represents the connective tissue *within* one individual or family group's home range (like a bear's seasonal shift between a spring and fall feeding patch) — not a migration route between two unrelated populations.
- **Open question, not yet built into the app:** whether a Hot Zone + a connected Refuge + the corridor between them adds up to a plausible single home-range size is a useful sanity check, but the app does not currently calculate or flag this.
            """)
            st.caption("Sources: New England Primate Conservancy, Britannica, National Geographic, Smithsonian National Zoo, PBS Nature, SeaWorld/Busch Gardens, Better Planet Education, Bear Hunting Magazine (PA home range study), BearWise, Florida FWC, Virginia DWR.")

    elif "Infrasound" in lib_choice:
        st.subheader("🔊 Infrasound Physics & Attenuation Profiles")
        st.caption("General reference — covers the phenomenon broadly, not tied to any one search sector. For sources actually logged near you, see the Local Intel drawer above the map.")

        st.markdown("### Attenuation & Propagation")
        st.latex(r"\text{Loss} = 20 \times \log_{10}(R / R_0) + \alpha \times R")
        st.write("Sub-audible waves (<20 Hz) experience minimal atmospheric absorption (~0.001 dB/km), letting them propagate 40–80+ miles through forest canopy and terrain that would fully block audible sound.")

        st.markdown("### 📏 Distance Traveled vs. Distance Felt")
        st.write("""
        These are not the same number, and the app now distinguishes them:
- **Distance traveled** — how far the wave remains physically measurable by an instrument.
- **Distance felt** — how far a person would actually notice a physiological effect. This threshold is shorter than the full travel distance, since amplitude decays with distance and the body needs enough of it to register anything.
        """)

        st.markdown("### 🗂️ The Four Source Categories")
        for key, info in INFRASOUND_TYPES.items():
            with st.expander(f"{info['label']} — {info['freq_range']}"):
                st.write(f"**Cause:** {info['cause']}")
                st.write(f"**Character:** {info['character']}")
                st.write(f"**Typical felt zone:** ~{info['felt_miles']} miles | **Typical detectable range:** ~{info['travel_miles']} miles")
                st.caption(info["effect"])

        st.markdown("### 🧠 Human Physiological & Neurological Effects by Band")
        st.write("""
- **1.0 – 7.0 Hz (Inner Ear / Vestibular Resonance):** Matches the resonant frequency of inner ear fluid — dizziness, pressure headaches, fatigue, loss of balance.
- **7.0 – 12.0 Hz (Central Nervous System Resonance):** Overlaps human alpha brain waves (8–12 Hz) — hyper-vigilance, unexplained dread, a sense of being watched.
- **18.0 – 19.0 Hz (Ocular Resonance) — the "Ghost Frequency":** Matches the eyeball's own resonant frequency (~18.9 Hz) — visual smearing, peripheral shadow artifacts, blurred depth perception. Documented by engineer Vic Tandy in 1998, after he traced his own "ghost" sighting at a Coventry lab to a fan emitting 18.98 Hz; when the fan was switched off, the sighting and the accompanying dread stopped. Published as "The Ghost in the Machine," *Journal of the Society for Psychical Research*.
- **50 – 100 Hz harmonics (Chest Wall Pressure):** Audible upper harmonics accompanying an infrasound burst can vibrate the chest wall — felt pressure or breathlessness.
        """)
        st.caption("The 18-19 Hz band is the single most important one for this app's purpose: it's a documented, testable natural cause for exactly the 'shadow figure' and 'dread' reports that push researchers toward esoteric explanations.")
        st.caption("Effects are dose- and individual-dependent; this table describes documented tendencies by frequency band, not guaranteed outcomes.")

    elif "Sightings" in lib_choice or "BFRO" in lib_choice:
        st.subheader("👣📜 Sightings & Historical Accounts Vault")
        available_sources = sorted(set(item.get("source", "BFRO") for item in sightings_data))
        source_filter = st.radio("Filter by source:", ["All"] + available_sources, horizontal=True, key="sightings_source_filter")
        filtered_sightings = sightings_data if source_filter == "All" else [item for item in sightings_data if item.get("source", "BFRO") == source_filter]

        st.write(f"Displaying **{len(filtered_sightings)}** active sector records:")
        for item in filtered_sightings[:25]:
            raw_id = str(item.get('report_id', item.get('id', ''))).strip()
            item_source = item.get("source", "BFRO")
            icon = "👣" if "BFRO" in str(item_source) else "📜"
            st.markdown(f"#### {icon} {item.get('title')} ({item.get('event_date', 'N/A')})")
            st.caption(f"Source: {item_source}")
            st.info(item.get('summary', 'No summary transcript recorded.'))
            if raw_id.isdigit():
                st.markdown(f"[📄 View Full BFRO Report #{raw_id}](https://www.bfro.net/GDB/show_report.asp?id={raw_id})")
            st.markdown("---")

    elif "Researcher Archives" in lib_choice:
        st.subheader("🔬 Researcher Archives")
        st.caption("Where the foundational Sasquatch researchers' actual working materials live — not just their published books. Verification status shown honestly for each claim.")

        if not raw_researcher_archives:
            st.info("Researcher archives file not found or empty.")
        else:
            for item in raw_researcher_archives:
                researcher_name_row = item.get('researcher_name', 'Unknown')
                with st.expander(f"👤 {researcher_name_row}", expanded=False):
                    st.write(f"**Credentials:** {item.get('credentials', '')}")
                    st.markdown("#### 📝 Biography")
                    st.write(item.get('stance', ''))

                    summation = item.get('summation_points', '')
                    if summation and str(summation) != "nan":
                        st.markdown("---")
                        st.markdown("#### 📌 Summation of Key Positions")
                        st.caption("A distilled point-by-point summary of this researcher's core conclusions — for quick reference alongside the biography above.")
                        for line in str(summation).split("\n"):
                            if line.strip():
                                st.markdown(f"- {line.strip()}")

                    st.markdown("---")
                    st.write(f"**Key publications:** {item.get('key_publications', '')}")
                    st.write(f"**Where their materials actually live:** {item.get('archive_location', '')}")
                    st.write(f"**Access:** {item.get('archive_access', '')}")
                    st.caption(f"_Verification: {item.get('verification_status', '')}_")
                    ref = item.get('reference_url')
                    if ref and str(ref) != "nan":
                        st.markdown(f"[Source]({ref})")

                    if "Krantz" in str(researcher_name_row):
                        st.markdown("---")
                        st.markdown("**The real finding aid, extracted and readable right here — no download, no embedding tricks that break:**")
                        with st.expander("📖 Key contents from the real finding aid", expanded=False):
                            st.markdown("""
**Collection:** Grover Sanders Krantz papers, NAA.2003-21, National Anthropological Archives, Smithsonian Institution
**Dates:** 1904-2001 (bulk 1955-2001) — 7.38 linear feet, 14 manuscript boxes, 47 floppy disks, 9 audio cassettes

**The 9 series:**
1. Correspondence, 1964, 1974-2001
2. Writings, 1955-2001
3. Research, 1959-2001
4. Professional Activities, 1958-2001
5. **Sasquatch, 1963-2001**
6. Teaching, 1957-2001
7. Biographical and Personal Files, 1904-1911, 1931, 1952-2002
8. Sound Recordings, 1988-1997, undated
9. Electronic Records, 1987-2001

**Real Sasquatch-specific publications from his bibliography:**
- "Anatomy and Dermatoglyphics of Three Sasquatch Footprints," *Cryptozoology* 2 (1983): 53-81
- "A Reconstruction of the Skull of *Gigantopithecus blacki* and a Comparison with a Living Form," *Cryptozoology* 5 (1987): 24-39
- *Big Footprints: A Scientific Inquiry into the Reality of Sasquatch* (1992)
- *Bigfoot Sasquatch Evidence* (1999)

**Note worth knowing before requesting anything:** some materials in the collection are written in "noospel," a phonetic spelling system Krantz invented himself — not everything is straightforwardly readable even once accessed. Access to the physical papers requires an appointment with the National Anthropological Archives; the finding aid itself (what you're reading here) is public domain (CC0).
                            """)
                        st.caption("Want the actual full PDF instead of this summary? It opens as a plain, ordinary link — no embedding, no loop.")
                        st.markdown(f"[📄 Open the real finding aid PDF]({KRANTZ_PDF_URL})")

            st.markdown("---")
            st.markdown("### 🤝 Convergence & Divergence Across These Four Researchers")
            st.caption("Four people, four completely different backgrounds — a physical anthropologist, a wildlife biologist, a field investigator, and a journalist — who spent decades on this independently. Where they land in the same place matters; where they don't is just as informative.")

            st.markdown("""
**Where they converge, almost word for word:**

All four treat this as a biological question, full stop — not one of them entertains a paranormal, spiritual, or extra-dimensional framing anywhere in their published work. That's not a small thing across four independent careers spanning the 1960s through the 2010s.

Krantz and Bindernagel independently make almost the identical argument about the missing-bones objection: finding the remains of *any* large, low-density wild mammal — a bear, a cougar, a wolf — is already genuinely rare in the field, so a Sasquatch skeleton's absence isn't the smoking gun skeptics treat it as. Two scientists, different specialties, same argument, arrived at separately.

Krantz and Dahinden go a step further and converge on something stricter: neither one believed eyewitness testimony, however abundant, would ever be enough. Both explicitly named a type specimen — an actual body, bone, or tissue sample — as the only thing that would satisfy mainstream science. Krantz spent nights driving back roads with a rifle for exactly this reason; Dahinden spent decades trying to get the Patterson-Gimlin film in front of anyone who could authenticate it as the next best thing.

Green and Dahinden converge on method more than conclusion: both were essentially applying an outside professional discipline to the subject — Green's newspaper-editor standard of signed affidavits and corroborated timelines, Dahinden's insistence on hard physical proof over stories — rather than accepting testimony on its own terms the way a purely enthusiast-led search might.

**Where they genuinely diverge:**

Bindernagel is the real outlier on the "what would it take" question, and it's worth sitting with rather than smoothing over. Where Krantz and Dahinden treat the *absence* of a type specimen as the field's central problem — something to be solved by finding a body — Bindernagel's later work argues the deeper problem isn't a lack of evidence at all. He believed mainstream science was dismissing the *existing* evidence without ever formally appraising it, creating a closed loop: evidence gets ignored because the subject is dismissed as a hoax, and it stays dismissed as a hoax because the evidence was never formally examined. That's a genuinely different diagnosis of what's actually broken — Krantz and Dahinden say "the data isn't there yet," Bindernagel says "the data is being refused a fair hearing."

**A pattern worth naming directly, since it touches all four:**

There's a real, well-documented dynamic in how experts evaluate ambiguous evidence: an anomaly handed to a specialist cold — "what is this?" — tends to get their genuine best analysis. The same anomaly handed over with the question already framed as "is this Bigfoot?" tends to get a defensive, socially-cautious answer instead, regardless of the specialist's actual expertise. Krantz felt this personally — his own tenure and academic standing took real, lasting damage the moment his name became "the Bigfoot professor," independent of how rigorous his underlying dermal-ridge work actually was. Bindernagel's "scientific taboo" argument is, in a real sense, this exact same dynamic described from the other side of the microscope. If the field's next real breakthrough comes from a specialist recognizing something unusual, it will very likely be because the sample reached them *before* the label did, not because of it.
            """)

    elif "Field Science" in lib_choice:
        st.subheader("🔬📋 Field Science & Evidence Standards")
        st.caption("How to document something well enough that a real specialist takes a second look — and a real example of what happens when that's tried properly.")

        st.markdown("""
### 📸 Documenting Evidence So It Holds Up

The gap between "interesting field find" and "something a specialist will actually examine" usually comes down to basic documentation discipline, borrowed straight from standard wildlife biology and forensic field practice:

- **Include a real scale reference in every photo** — a ruler, a known object, even a boot for size comparison. A measurement claimed in a caption is worth far less than one visible in the frame.
- **Multiple angles, not one hero shot** — straight-on, oblique, and raking light (low sun angle) reveal depth and pressure-ridge detail that a single overhead photo flattens out.
- **Record exact GPS coordinates**, not a general area description. This app's own field log form captures latitude/longitude automatically for exactly this reason.
- **Document before you touch anything.** Handling a track or a hair sample before it's photographed and measured can destroy the fine detail (dermal ridges, weight-distribution patterns) that actually matters for analysis — and can introduce contaminating DNA onto a sample, which matters enormously for the genetic case study below.
- **Note the conditions**, not just the find: substrate type (mud, sand, snow), recent weather, and time since the substrate was last disturbed. Temperature and moisture change how fast a track degrades, which affects how it should be interpreted.
- **Separate what you observed from what you concluded.** This is precisely the "Hard Physical Facts" vs. "Observer Conjecture & Narrative" split already built into this app's own Field Log submission form below — it's not a formality, it's the same discipline field biologists and forensic investigators use to keep raw observation from getting contaminated by interpretation.

### 🧬 A Real Case Study: What Happens When This Is Done Right

In 2012, Oxford geneticist Bryan Sykes and the Lausanne Museum of Zoology put out an open, worldwide call: send in any hair sample you believe came from a Yeti, Bigfoot, Almasty, or Orang Pendek, and it will be tested blind, using the same standard mitochondrial DNA methods used in any ordinary wildlife genetics study. No mysticism, no leading questions — just standard 12S RNA sequencing after rigorous decontamination, published in a real peer-reviewed journal regardless of the result.

37 samples came in. 30 yielded enough DNA to sequence. All of them matched known species — mostly bears, along with a few domestic animals. Two samples, both from the Himalayas (one from Ladakh, India, one from Bhutan), came back with their closest genetic match to an ancient Pleistocene polar bear — not a modern one, and not a species known to currently live there, which raised real questions about an unrecognized bear lineage or hybrid. It's worth being honest that this specific finding was later disputed: other researchers (Edwards & Barnett, 2015) argued the result was more likely degraded DNA from an ordinary modern brown bear, misread as an ancient polar bear signature — a genuine, unresolved scientific disagreement, not a settled fact either way.

The result wasn't proof of anything cryptid. But the methodology is exactly the point Bindernagel's "scientific taboo" argument and the framing-effect discussion above are both getting at: every sample was tested on its own physical merits, by real specialists, with no requirement to first accept or reject what it was being submitted *as*. That's the model — real science published in *Proceedings of the Royal Society B*, citable, checkable, and just as willing to say "this is a bear" as it would have been to say something else.

*Source: Sykes, Mullis, Hagenmuller, Melton & Sartori, "Genetic analysis of hair samples attributed to yeti, bigfoot and other anomalous primates," Proc. R. Soc. B 281 (2014): 20140161.*

### 🔗 Real External Tools Worth Using in the Field

- **[iNaturalist](https://www.inaturalist.org/)** — a real, live citizen-science identification platform. Genuinely useful for ruling out mundane misidentification (an unusual track, an odd call) before assuming something's unexplained — the same "check the boring explanation first" discipline every researcher in this archive practiced.
- **[NMSU Extension: Identifying and Preserving Wildlife Tracks](https://pubs.nmsu.edu/_circulars/CR561/)** — a real university extension field guide covering track measurement, common misidentifications, and preservation technique.
- **Macaulay Library (Cornell Lab) and Xeno-Canto** — already linked in this app's Bioacoustics tab above — real recorded-call databases for ruling out the local species most often mistaken for Sasquatch vocalizations.
        """)


with st.expander("🗑️ Junk Drawer — Debunked Claims, Misattributions & Pseudoscience", expanded=False):
    st.caption("This is exactly why science stays skeptical of Bigfoot research — and exactly what a serious research tool needs to be honest about. Acknowledged and explained here, never endorsed.")

    if not all_junk_records:
        st.info("Junk Drawer file not found or empty.")
    else:
        overview_items = [i for i in all_junk_records if i.get("drawer_tab") == "Overview"]

        def render_junk_entry(item):
            nutshell = item.get('nutshell')
            st.markdown(f"#### 🗑️ {item.get('item_name', 'Untitled')}")
            if nutshell and str(nutshell) != "nan":
                st.info(f"**In a nutshell:** {nutshell}")
            with st.expander("Full story"):
                claimed = item.get('what_gets_claimed', '')
                if claimed and "N/A" not in str(claimed):
                    st.markdown(f"**The phenomenon:** {claimed}")
                st.error(f"**The science:** {item.get('why_its_wrong', '')}")
                field_test = item.get('field_test', '')
                if field_test and str(field_test) != "nan":
                    if "None applicable" in str(field_test) or "Not applicable" in str(field_test):
                        st.caption(f"🧪 **Field test:** {field_test}")
                    else:
                        st.success(f"**🧪 Field test:** {field_test}")
                ref = item.get('reference_url')
                if ref and str(ref) != "nan":
                    st.markdown(f"[Source]({ref})")
            st.markdown("---")

        junk_tab1, junk_tab2, junk_tab3, junk_tab4 = st.tabs(["🪶 Indigenous", "📰 Media", "🕵️ Conspiracy", "👻 Paranormal Bigfoot"])
        tab_map = {"Indigenous": junk_tab1, "Media": junk_tab2, "Conspiracy": junk_tab3, "Paranormal Bigfoot": junk_tab4}
        for tab_name, tab_obj in tab_map.items():
            with tab_obj:
                if tab_name == "Media" and overview_items:
                    st.markdown("### 🚩 How To Spot This Stuff — Real Patterns Found In Our Own Research")
                    for item in overview_items:
                        st.write(f"- **{item.get('item_name', '').replace('Red Flag: ', '')}** — {item.get('nutshell', item.get('why_its_wrong', ''))}")
                    st.markdown("---")
                tab_items = [i for i in all_junk_records if i.get("drawer_tab") == tab_name]
                if not tab_items:
                    st.info("Nothing filed here yet.")
                for item in tab_items:
                    render_junk_entry(item)


with st.expander("📝 Submit Investigator Field Log (Facts vs. Conjecture Mode)", expanded=False):
    st.caption("""
    **How this works:** Enter a Researcher Name in the sidebar first -- that's what lets you find and edit your own entries later. Then fill out the form below: put only measured, observed facts in **Hard Physical Facts** (measurements, depth, scale markers), and put your interpretation or hypothesis in **Observer Conjecture & Narrative** -- the app keeps these separate on purpose. Choose **Private Vault** if you want it visible only to you, or **Public Community Layer** if you want it visible to everyone. Entries are saved locally in `data/investigator_logs_rows.csv`, and you can edit or delete them in **📋 My Entries** further down the page.
    """)
    if not researcher_name:
        st.info("Enter a Researcher Name in the sidebar before submitting a Field Log entry, so you can find and manage it later.")
    with st.form("investigator_log_form"):
        visibility = st.radio("Storage Mode:", ["🔒 Private Vault", "🌐 Public Community Layer"], horizontal=True)
        obs_type = st.selectbox("Type", ["Visual Observation", "Suspect Impression", "Potential Nesting Site", "Vegetation Disturbance", "Acoustic Event"])
        physical_notes = st.text_area("Hard Physical Facts", placeholder="Measurements, trackway depth, scale markers...")
        field_narrative = st.text_area("Observer Conjecture & Narrative", placeholder="Hypothesis, perceived behavior...")
        submitted = st.form_submit_button("💾 Save Field Log", use_container_width=True)
        if submitted:
            if not researcher_name:
                st.warning("Enter a Researcher Name in the sidebar first.")
            else:
                try:
                    existing_log_ids = [int(l["id"]) for l in all_investigator_logs if str(l.get("id", "")).isdigit()]
                    next_log_id = (max(existing_log_ids) + 1) if existing_log_ids else 1
                    all_investigator_logs.append({
                        "id": next_log_id,
                        "created_at": datetime.now().isoformat(),
                        "submitted_by": researcher_name,
                        "is_public": "Public" in visibility,
                        "observation_type": obs_type,
                        "event_date": str(datetime.now().date()),
                        "latitude": lat,
                        "longitude": lon,
                        "physical_evidence_notes": physical_notes,
                        "field_narrative": field_narrative,
                        "ethics_agreed": True,
                    })
                    save_local_csv_records(
                        INVESTIGATOR_LOGS_CSV_PATH,
                        all_investigator_logs,
                        ["id", "created_at", "submitted_by", "is_public", "observation_type", "event_date", "latitude", "longitude", "physical_evidence_notes", "field_narrative", "ethics_agreed"],
                    )
                    st.success("Log saved!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error saving log: {e}")

with st.expander("📋 My Entries", expanded=False):
    st.caption("Field Log entries and Saved Searches tied to your Researcher Name -- view, edit, and delete your own.")
    if not researcher_name:
        st.info("Enter a Researcher Name in the sidebar to see your own entries here.")
    else:
        my_tab1, my_tab2 = st.tabs(["📝 My Field Logs", "💾 My Saved Searches"])
        with my_tab1:
            mine_data = [
                l for l in all_investigator_logs
                if str(l.get("submitted_by", "")).strip() == researcher_name
            ]
            if not mine_data:
                st.caption("No Field Log entries yet under this name.")
            for entry in mine_data:
                vis = "🌐 Public" if _parse_bool(entry.get("is_public")) else "🔒 Private"
                st.markdown(f"**{entry.get('observation_type', 'Entry')}** — {vis} — {entry.get('event_date', '')}")
                with st.expander("✏️ View / Edit this entry"):
                    edit_key = entry.get("id")
                    new_facts = st.text_area("Hard Physical Facts", value=str(entry.get("physical_evidence_notes") or ""), key=f"edit_facts_{edit_key}")
                    new_narrative = st.text_area("Observer Conjecture & Narrative", value=str(entry.get("field_narrative") or ""), key=f"edit_narrative_{edit_key}")
                    new_visibility = st.radio(
                        "Storage Mode:", ["🔒 Private Vault", "🌐 Public Community Layer"],
                        index=1 if _parse_bool(entry.get("is_public")) else 0, horizontal=True, key=f"edit_vis_{edit_key}"
                    )
                    col_e1, col_e2 = st.columns(2)
                    if col_e1.button("💾 Save changes", key=f"save_log_{edit_key}", use_container_width=True):
                        try:
                            for l in all_investigator_logs:
                                if str(l.get("id")) == str(edit_key):
                                    l["physical_evidence_notes"] = new_facts
                                    l["field_narrative"] = new_narrative
                                    l["is_public"] = "Public" in new_visibility
                            save_local_csv_records(
                                INVESTIGATOR_LOGS_CSV_PATH,
                                all_investigator_logs,
                                ["id", "created_at", "submitted_by", "is_public", "observation_type", "event_date", "latitude", "longitude", "physical_evidence_notes", "field_narrative", "ethics_agreed"],
                            )
                            st.success("Updated.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Couldn't update: {e}")
                    if col_e2.button("🗑️ Delete this entry", key=f"del_log_{edit_key}", use_container_width=True):
                        try:
                            updated_logs = [l for l in all_investigator_logs if str(l.get("id")) != str(edit_key)]
                            save_local_csv_records(
                                INVESTIGATOR_LOGS_CSV_PATH,
                                updated_logs,
                                ["id", "created_at", "submitted_by", "is_public", "observation_type", "event_date", "latitude", "longitude", "physical_evidence_notes", "field_narrative", "ethics_agreed"],
                            )
                            st.success("Deleted.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Couldn't delete: {e}")
                st.markdown("---")
        with my_tab2:
            all_saved_for_tab = load_local_csv_records(SAVED_SEARCHES_CSV_PATH)
            mine_s_data = [
                s for s in all_saved_for_tab
                if str(s.get("researcher_name", "")).strip() == researcher_name
            ]
            if not mine_s_data:
                st.caption("No Saved Searches yet under this name -- use the sidebar to save one.")
            for s_entry in mine_s_data:
                st.write(f"**{s_entry.get('label', 'Untitled')}** — {s_entry.get('location_name', '')} ({s_entry.get('radius_miles', '')} mi)")

with st.expander(f"🏕️ Regional Campsites & Backcountry Access Points (Within {radius_miles} miles)", expanded=False):
    if camps_data:
        st.write(f"Found **{len(camps_data)}** campsites in active sector (out of {len(raw_camps)} total in `data/campsites.csv`):")
        for c in camps_data[:25]:
            notes_suffix = f" — {c['notes']}" if c.get("notes") else ""
            st.write(f"🏕️ **{c.get('name', 'Campsite')}** | Type: `{c.get('type', 'Primitive')}` | Coords: `{c.get('latitude')}, {c.get('longitude')}`{notes_suffix}")
    else:
        st.info("No campsites indexed in active sector radius. Check `data/campsites.csv`.")

with st.expander("📡 Offline Field Export & GPX Package", expanded=False):
    gpx_data = generate_gpx(lat, lon, loc_name, sightings_data, camps_data, audio_data, user_logs_data)
    st.download_button(label="📥 Download Active Area GPX Package", data=gpx_data, file_name="bigfoot_field_zone.gpx", mime="application/gpx+xml")
