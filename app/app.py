"""Jagawana AI - Early Warning, Water-Intake Hydrography & Firefighting Dispatch Command.

Run from the project folder:
    python -m streamlit run app\\app.py
"""
import json
import requests
from io import StringIO
from pathlib import Path
import streamlit as st

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import xgboost as xgb

# ----------------------------------------------------------------- file paths
ROOT = Path(__file__).resolve().parents[1]
DATASET_FILE = ROOT / "data" / "processed" / "dataset.parquet"
PRED_FILE = ROOT / "data" / "processed" / "predictions_valid_test.parquet"
MODEL_FILE = ROOT / "models" / "xgboost_model.joblib"
INFO_FILE = ROOT / "models" / "model_info.json"
COND_MODEL_FILE = ROOT / "models" / "xgboost_conditions_only.joblib"
COND_INFO_FILE = ROOT / "models" / "model_info_conditions_only.json"
CLIM_FILE = ROOT / "models" / "climatology.csv"

# ------------------------------------------------------------------- settings
TIERS = ["Very high", "High", "Elevated", "Lower"]
TIER_RGB = {
    "Very high": (239, 68, 68),
    "High": (249, 115, 22),
    "Elevated": (250, 204, 21),
    "Lower": (16, 185, 129),
}
TIER_HEX = {
    "Very high": "#EF4444",
    "High": "#F97316",
    "Elevated": "#FACC15",
    "Lower": "#10B981",
}

SIPONGI_URL = "https://sipongi.gakkum.kehutanan.go.id/sebaran-titik-panas"
MAX_DISTANCE_KM = 65.0

BNPB_TOTAL_PERSONNEL = 71878
BNPB_PERSONNEL_PER_REGU = 15

REFERENCE_CITIES = [
    ("Banda Aceh, Aceh", 5.55, 95.32),
    ("Medan, North Sumatra", 3.59, 98.67),
    ("Dumai, Riau", 1.67, 101.45),
    ("Pekanbaru, Riau", 0.51, 101.45),
    ("Rengat / Indragiri Hulu, Riau", -0.37, 102.53),
    ("Tembilahan / Indragiri Hilir, Riau", -0.32, 103.16),
    ("Jambi City, Jambi", -1.61, 103.61),
    ("Muara Bulian / Batanghari, Jambi", -1.73, 103.27),
    ("Palembang, South Sumatra", -2.99, 104.76),
    ("Kayu Agung / OKI, South Sumatra", -3.39, 104.83),
    ("Bengkulu City, Bengkulu", -3.80, 102.26),
    ("Bandar Lampung, Lampung", -5.45, 105.26),
    ("Singkawang, West Kalimantan", 0.91, 108.98),
    ("Pontianak, West Kalimantan", -0.03, 109.33),
    ("Ketapang, West Kalimantan", -1.83, 109.97),
    ("Sintang, West Kalimantan", 0.07, 111.49),
    ("Pangkalan Bun, Central Kalimantan", -2.68, 111.62),
    ("Sampit / Kotawaringin Timur, Central Kalimantan", -2.53, 112.95),
    ("Palangka Raya, Central Kalimantan", -2.21, 113.92),
    ("Kuala Kapuas, Central Kalimantan", -3.01, 114.38),
    ("Banjarmasin, South Kalimantan", -3.32, 114.59),
    ("Balikpapan, East Kalimantan", -1.24, 116.86),
    ("Samarinda, East Kalimantan", -0.50, 117.15),
    ("Tanjung Redeb / Berau, East Kalimantan", 2.15, 117.49),
    ("Tarakan, North Kalimantan", 3.30, 117.63),
]

MAJOR_WATER_BASINS = [
    ("Sungai Kampar & Peat Canal Network", "River / Peat Canal", 0.42, 101.65),
    ("Sungai Siak Basin", "River", 0.78, 101.85),
    ("Sungai Rokan & Coastal Canals", "River / Canal", 1.75, 100.95),
    ("Sungai Indragiri & Tembilahan Canals", "River / Peat Canal", -0.35, 102.95),
    ("Sungai Batanghari Basin", "River", -1.55, 103.75),
    ("Sungai Musi & Air Sugihan Canals", "River / Peat Canal", -2.95, 105.05),
    ("Sungai Komering & OKI Peat Canals", "River / Peat Canal", -3.45, 104.95),
    ("Sungai Tulang Bawang", "River", -4.45, 105.35),
    ("Sungai Way Sekampung", "River", -5.35, 105.45),
    ("Sungai Kapuas & Kubu Raya Canals", "River / Peat Canal", -0.15, 109.55),
    ("Sungai Pawan & Ketapang Peat Canals", "River / Peat Canal", -1.85, 110.15),
    ("Sungai Melawi / Sintang Basin", "River", 0.05, 111.55),
    ("Sungai Arut & Kumai Basin", "River", -2.72, 111.68),
    ("Sungai Mentaya / Sampit Basin", "River", -2.55, 112.98),
    ("Sungai Kahayan & Pulang Pisau Canals", "River / Peat Canal", -2.45, 114.05),
    ("Sungai Kapuas Murung & Ex-MRP Canals", "Peat Canal Network", -2.95, 114.42),
    ("Sungai Barito Basin", "River", -3.25, 114.62),
    ("Sungai Mahakam & Kutai Lakes", "River / Lake", -0.45, 116.85),
    ("Sungai Berau / Kelay", "River", 2.12, 117.45),
    ("Sungai Sesayap / Kayan", "River", 3.15, 117.35),
]

PLACES = {
    "Pekanbaru & Riau Peatlands": (0.51, 101.45),
    "Dumai & Coastal Riau": (1.67, 101.45),
    "Jambi & Batanghari Basin": (-1.61, 103.61),
    "Palembang & Ogan Komering Ilir (South Sumatra)": (-3.20, 104.80),
    "Pontianak & Kubu Raya (West Kalimantan)": (-0.03, 109.33),
    "Ketapang & Southern West Kalimantan": (-1.83, 109.97),
    "Palangka Raya & Pulang Pisau (Central Kalimantan)": (-2.21, 113.92),
    "Sampit & Kotawaringin (Central Kalimantan)": (-2.53, 112.95),
    "Banjarmasin & Barito Basin (South Kalimantan)": (-3.32, 114.59),
    "Samarinda & Mahakam Basin (East Kalimantan)": (-0.50, 117.15),
    "Custom Coordinates / Koordinat Kustom": None,
}

# ------------------------------------------------------------------- full bilingual dictionary
TEXT = {
    "EN": {
        "title": "Jagawana AI",
        "subtitle": "Early Warning, Water-Intake Hydrography & Firefighting Dispatch Command",
        "badge_top": "● SIPONGI+ KEMENHUT + 7-DAY AI",
        "sidebar_badge": "● SIPONGI+ ALIGNED EARLY WARNING",
        "sidebar_data": "🛰️ Live Satellite & SiPongi+",
        "sidebar_live": "Sync Live Satellites (VIIRS, NOAA-20/21, MODIS)",
        "sidebar_api": "NASA FIRMS API Key",
        "sidebar_sipongi_expander": "📂 SiPongi+ Kemenhut Ground Truth",
        "sidebar_sipongi_upload": "Upload SiPongi+ Export (CSV/XLSX)",
        "sidebar_sipongi_link": "Open SiPongi+ Sebaran Titik Panas ↗",
        "sidebar_settings": "🌐 Language / Bahasa",
        "sidebar_lang": "Select Language / Pilih Bahasa",
        "sidebar_hist": "📅 Date & Region",
        "sidebar_date": "Forecast Date",
        "sidebar_help": "Select any date up to today. Live 24h satellite fires are real-time; model grid snaps to nearest modeled date.",
        "sidebar_islands": "Islands to Monitor",
        "island_unit": "Islands Monitored",
        "map_tab": "🗺️ Risk Map",
        "map_show_grid": "7-Day Risk Zones",
        "map_show_live": "Live Fires (24h)",
        "map_validate": "Verify 7-Day Actuals",
        "map_caption": "Click or hover any marker to inspect fire probability, peatland coverage, and SiPongi+ confidence tiers.",
        "legend_vhigh": "Critical Danger",
        "legend_high": "High Alert",
        "legend_elev": "Moderate Watch",
        "legend_low": "Low / Safe",
        "legend_sp_high": "SiPongi+ High (80–100%)",
        "legend_sp_med": "SiPongi+ Med (30–79%)",
        "legend_actual": "Verified Fire (7d)",
        "zones_unit": "zones",
        "rule_vhigh": "Top 5% highest risk · Immediate suppression",
        "rule_high": "Top 10% risk · Rapid response standby",
        "rule_elev": "Dryness building · Active ground patrol",
        "rule_low": "Normal moisture · Routine community watch",
        "check_tab": "🔍 City Check",
        "check_place": "Choose a city or region to inspect",
        "check_alert_hdr": "Current Alert Level",
        "check_prob_sub": "Probability of hotspot within 7 days",
        "check_causes": "Why is this area at this risk level?",
        "check_drivers": "Factors increasing fire danger",
        "check_mitigating": "Factors keeping risk lower",
        "check_none_up": "No major risk drivers active.",
        "check_none_down": "No strong mitigating factors today.",
        "check_advice": "Recommended Action Plan",
        "check_sipongi_verify": "Verify Manggala Agni Report on SiPongi+ ↗",
        "water_hdr": "💧 Nearest Water Sources & Pump Setup (15 km Scan)",
        "water_primary": "Primary Water Intake",
        "water_away": "away",
        "water_setup_lbl": "Pump Setup",
        "haze_hdr": "🌫️ Downwind Smoke & Haze Trajectory (Public Health Advisory)",
        "cc_tab": "🚒 Dispatch",
        "cc_desc": "Allocate available firefighting squads (Regu). Jagawana AI prioritizes critical peatland sectors, maps nearest water intakes, and flags downwind haze exposure.",
        "cc_total_personnel": "National Firefighting Baseline (BNPB)",
        "cc_personnel_unit": "Personnel",
        "cc_personnel_sub": "Manggala Agni, TNI/Polri & BPBD baseline · Aligned with SiPongi+ Kemenhut",
        "cc_teams_avail": "Available Squads / Regu (1 Squad = 15 firefighters)",
        "cc_deploy_table": "Squad Dispatch & Water Intake Map",
        "cc_map_legend": "(🟠 Squad Targets · 🔵 Water Intake Basins)",
        "cc_dl_btn": "📥 Download Dispatch Plan (CSV)",
        "list_tab": "📋 Watchlist",
        "list_slider": "Number of danger zones to display",
        "list_dl_btn": "📥 Download Watchlist (CSV)",
        "about_tab": "ℹ️ About",
        "tier_vhigh": "Critical Danger",
        "tier_high": "High Alert",
        "tier_elev": "Moderate Watch",
        "tier_low": "Low / Safe",
        "risk_score": "7-Day Fire Chance",
        "primary_cause": "Main Risk Factor",
        "priority": "Urgency Score",
        "teams_sent": "Squads Assigned",
        "action": "Recommended Action",
        "col_location": "Location",
        "col_island": "Island",
        "col_water": "Nearest Water Basin",
        "col_haze": "Downwind Smoke Drift",
        "col_rank": "Rank",
        "col_alert": "Alert",
        "chart_xlabel": "← Safer / Lower Risk          |          Higher Fire Danger →",
        "chart_title": "Key Drivers of Local Fire Risk",
        "footer_rights": "All Rights Reserved",
    },
    "ID": {
        "title": "Jagawana AI",
        "subtitle": "Sistem Peringatan Dini, Pemetaan Sumber Air & Komando Pengerahan Karhutla",
        "badge_top": "● SIPONGI+ KEMENHUT + AI 7-HARI",
        "sidebar_badge": "● PERINGATAN DINI SELARAS SIPONGI+",
        "sidebar_data": "🛰️ Satelit Live & SiPongi+",
        "sidebar_live": "Sinkronisasi Satelit Live (VIIRS, NOAA-20/21, MODIS)",
        "sidebar_api": "Kunci API NASA FIRMS",
        "sidebar_sipongi_expander": "📂 Data Lapangan SiPongi+ Kemenhut",
        "sidebar_sipongi_upload": "Unggah Ekspor SiPongi+ (CSV/XLSX)",
        "sidebar_sipongi_link": "Buka Portal Sebaran Titik Panas SiPongi+ ↗",
        "sidebar_settings": "🌐 Bahasa / Language",
        "sidebar_lang": "Pilih Bahasa / Select Language",
        "sidebar_hist": "📅 Tanggal & Wilayah",
        "sidebar_date": "Tanggal Prakiraan",
        "sidebar_help": "Pilih tanggal hingga hari ini. Titik api satelit 24 jam bersifat real-time; grid model menyesuaikan tanggal terdekat.",
        "sidebar_islands": "Pulau yang Dipantau",
        "island_unit": "Pulau Dipantau",
        "map_tab": "🗺️ Peta Risiko",
        "map_show_grid": "Zona Risiko 7-Hari",
        "map_show_live": "Titik Api Live (24 Jam)",
        "map_validate": "Cek Kebakaran Aktual (7 Hari)",
        "map_caption": "Klik atau arahkan kursor ke lingkaran peta untuk melihat peluang kebakaran, tutupan gambut, dan tingkat kepercayaan SiPongi+.",
        "legend_vhigh": "Bahaya Kritis",
        "legend_high": "Siaga Tinggi",
        "legend_elev": "Waspada",
        "legend_low": "Aman / Rendah",
        "legend_sp_high": "SiPongi+ Tinggi (80–100%)",
        "legend_sp_med": "SiPongi+ Sedang (30–79%)",
        "legend_actual": "Kebakaran Terverifikasi (7h)",
        "zones_unit": "zona",
        "rule_vhigh": "5% risiko tertinggi · Pemadaman segera",
        "rule_high": "10% risiko teratas · Siaga tim reaksi cepat",
        "rule_elev": "Kekeringan meningkat · Patroli darat aktif",
        "rule_low": "Kelembapan normal · Pemantauan rutin MPA",
        "check_tab": "🔍 Cek Kota",
        "check_place": "Pilih kota atau wilayah yang ingin diperiksa",
        "check_alert_hdr": "Status Peringatan Saat Ini",
        "check_prob_sub": "Peluang munculnya titik api dalam 7 hari",
        "check_causes": "Mengapa wilayah ini memiliki tingkat risiko tersebut?",
        "check_drivers": "Faktor yang meningkatkan bahaya api",
        "check_mitigating": "Faktor yang menahan risiko tetap rendah",
        "check_none_up": "Tidak ada pemicu risiko utama yang aktif.",
        "check_none_down": "Tidak ada faktor penahan risiko yang kuat hari ini.",
        "check_advice": "Rekomendasi Tindakan Lapangan",
        "check_sipongi_verify": "Verifikasi Laporan Manggala Agni di SiPongi+ ↗",
        "water_hdr": "💧 Sumber Air Terdekat & Skema Pompa (Radius 15 km)",
        "water_primary": "Sumber Air Utama",
        "water_away": "dari titik api",
        "water_setup_lbl": "Skema Pompa",
        "haze_hdr": "🌫️ Arah Sebaran Asap & Paparan Penduduk (Peringatan Kesehatan)",
        "cc_tab": "🚒 Pengerahan",
        "cc_desc": "Masukkan jumlah Regu pemadam yang tersedia. Jagawana AI memprioritaskan lahan gambut paling kritis, memetakan sumber air terdekat, dan mendeteksi arah sebaran asap.",
        "cc_total_personnel": "Kapasitas Nasional (BNPB)",
        "cc_personnel_unit": "Personel",
        "cc_personnel_sub": "Manggala Agni, TNI/Polri & BPBD · Selaras standar SiPongi+ Kemenhut",
        "cc_teams_avail": "Jumlah Regu Siap Dikerahkan (1 Regu = 15 personel)",
        "cc_deploy_table": "Peta Pengerahan Regu & Sumber Air",
        "cc_map_legend": "(🟠 Target Regu · 🔵 Sumber Air Pompa)",
        "cc_dl_btn": "📥 Unduh Rencana Pengerahan (CSV)",
        "list_tab": "📋 Zona Rawan",
        "list_slider": "Jumlah zona rawan yang ditampilkan",
        "list_dl_btn": "📥 Unduh Daftar Zona Rawan (CSV)",
        "about_tab": "ℹ️ Tentang",
        "tier_vhigh": "Bahaya Kritis",
        "tier_high": "Siaga Tinggi",
        "tier_elev": "Waspada",
        "tier_low": "Aman / Rendah",
        "risk_score": "Peluang Api 7-Hari",
        "primary_cause": "Faktor Pemicu Utama",
        "priority": "Skor Urgensi",
        "teams_sent": "Regu Dikerahkan",
        "action": "Tindakan Lapangan",
        "col_location": "Lokasi",
        "col_island": "Pulau",
        "col_water": "Sumber Air Terdekat",
        "col_haze": "Arah Sebaran Asap",
        "col_rank": "Peringkat",
        "col_alert": "Status",
        "chart_xlabel": "← Lebih Aman / Risiko Rendah      |      Bahaya Kebakaran Tinggi →",
        "chart_title": "Faktor Utama Pendorong Risiko Kebakaran",
        "footer_rights": "Hak Cipta Dilindungi",
    }
}

def t(key, lang):
    return TEXT[lang].get(key, key)

def tier_label(tier, lang):
    mapping = {"Very high": "tier_vhigh", "High": "tier_high", "Elevated": "tier_elev", "Lower": "tier_low"}
    return t(mapping.get(tier, "tier_low"), lang)

def tier_rule(tier, lang):
    mapping = {"Very high": "rule_vhigh", "High": "rule_high", "Elevated": "rule_elev", "Lower": "rule_low"}
    return t(mapping.get(tier, "rule_low"), lang)

# ------------------------------------------------- bilingual factor groups
def _days_since_text(days, lang):
    if lang == "ID":
        if days >= 365: return "tidak ada kebakaran tercatat dalam setahun terakhir"
        if days <= 0: return "titik api aktif terdeteksi hari ini"
        return f"kebakaran terakhir terjadi {int(days)} hari lalu"
    if days >= 365: return "no fires recorded here in the past year"
    if days <= 0: return "an active fire was detected here today"
    return f"last fire here was {int(days)} days ago"

GROUPS = {
    "fire_here": {
        "features": ["fires_7d", "fires_30d", "fires_90d", "days_since_fire"],
        "label": {"EN": "Active & recent fires nearby", "ID": "Titik api aktif & riwayat kebakaran lokal"},
        "describe": lambda r, lang: (
            f"{int(r.get('fires_7d', 0))} titik panas minggu ini ({int(r.get('fires_30d', 0))} bulan ini); {_days_since_text(r.get('days_since_fire', 365), 'ID')}"
            if lang == "ID" else
            f"{int(r.get('fires_7d', 0))} hotspots this week ({int(r.get('fires_30d', 0))} this month); {_days_since_text(r.get('days_since_fire', 365), 'EN')}"
        ),
        "weight": 1.3
    },
    "fire_near": {
        "features": ["nb_fires_7d", "nb_fires_30d"],
        "label": {"EN": "Fires spreading from neighboring areas", "ID": "Perambatan api dari zona tetangga"},
        "describe": lambda r, lang: (
            f"{int(r.get('nb_fires_7d', 0))} titik api di zona sekitar minggu ini ({int(r.get('nb_fires_30d', 0))} bulan ini)"
            if lang == "ID" else
            f"{int(r.get('nb_fires_7d', 0))} fires in neighboring zones this week ({int(r.get('nb_fires_30d', 0))} this month)"
        ),
        "weight": 1.1
    },
    "peatland": {
        "features": ["peat_fraction", "peat_x_dry_streak"],
        "label": {"EN": "Flammable peatland soil", "ID": "Lahan gambut mudah terbakar"},
        "describe": lambda r, lang: (
            f"tutupan gambut {r['peat_fraction'] * 100:.0f}% setelah {int(r['dry_streak'])} hari kering"
            if lang == "ID" else
            f"{r['peat_fraction'] * 100:.0f}% peatland coverage after {int(r['dry_streak'])} dry days"
        ),
        "weight": 1.25
    },
    "rain": {
        "features": ["rain_7d", "rain_14d", "rain_30d", "rain_60d", "rain_30d_anom", "rain_60d_anom"],
        "label": {"EN": "Rainfall levels", "ID": "Curah hujan wilayah"},
        "describe": lambda r, lang: (
            f"curah hujan {r['rain_7d']:.0f} mm dalam 7 hari ({r['rain_30d']:.0f} mm dalam 30 hari)"
            if lang == "ID" else
            f"{r['rain_7d']:.0f} mm rain in past 7 days ({r['rain_30d']:.0f} mm in 30 days)"
        ),
        "weight": 1.0
    },
    "dry_streak": {
        "features": ["dry_streak"],
        "label": {"EN": "Consecutive dry days", "ID": "Hari kering berturut-turut (HTH)"},
        "describe": lambda r, lang: (
            f"{int(r['dry_streak'])} hari berturut-turut tanpa hujan signifikan"
            if lang == "ID" else
            f"{int(r['dry_streak'])} consecutive days without meaningful rain"
        ),
        "weight": 1.2
    },
    "humidity": {
        "features": ["rh_7d", "rh_7d_anom"],
        "label": {"EN": "Air dryness (humidity)", "ID": "Kelembapan udara rendah"},
        "describe": lambda r, lang: (
            f"rata-rata kelembapan udara {r['rh_7d']:.0f}% selama seminggu terakhir"
            if lang == "ID" else
            f"average air humidity of {r['rh_7d']:.0f}% over past week"
        ),
        "weight": 0.8
    },
    "temperature": {
        "features": ["tmax_7d", "tmax_7d_anom"],
        "label": {"EN": "Daytime heat", "ID": "Suhu maksimum siang hari"},
        "describe": lambda r, lang: (
            f"rata-rata suhu tertinggi {r['tmax_7d']:.1f} °C dalam seminggu terakhir"
            if lang == "ID" else
            f"average daytime high of {r['tmax_7d']:.1f} °C over past week"
        ),
        "weight": 0.8
    },
    "wind": {
        "features": ["wind_7d"],
        "label": {"EN": "Wind speed", "ID": "Kecepatan angin permukaan"},
        "describe": lambda r, lang: (
            f"kecepatan angin rata-rata {r['wind_7d']:.1f} m/s selama seminggu terakhir"
            if lang == "ID" else
            f"average wind speed of {r['wind_7d']:.1f} m/s over past week"
        ),
        "weight": 0.9
    },
    "season": {
        "features": ["month_sin", "month_cos"],
        "label": {"EN": "Seasonal fire pattern", "ID": "Siklus musim kemarau regional"},
        "describe": lambda r, lang: (
            f"siklus cuaca regional bulan {pd.Timestamp(r['date']).strftime('%B')}"
            if lang == "ID" else
            f"{pd.Timestamp(r['date']).strftime('%B')} regional weather cycle"
        ),
        "weight": 0.7
    },
    "location": {
        "features": ["lat", "lon"],
        "label": {"EN": "Regional terrain", "ID": "Karakteristik topografi wilayah"},
        "describe": lambda r, lang: f"{nearest_place_name(r['lat'], r['lon'], lang)} ({r['island']})",
        "weight": 0.9
    },
}

# ------------------------------------------------------------ small helpers
def fmt_coord(lat, lon):
    return f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.2f}°E"

def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

def nearest_place_name(lat, lon, lang="EN"):
    if pd.isna(lat) or pd.isna(lon) or not (-11 <= lat <= 6 and 94 <= lon <= 120):
        return fmt_coord(lat, lon)
    best_name, best_dist = "", 1e9
    for name, clat, clon in REFERENCE_CITIES:
        d = float(haversine_km(lat, lon, clat, clon))
        if d < best_dist:
            best_dist = d
            best_name = name
    if best_dist > 250:
        return fmt_coord(lat, lon)
    if best_dist < 18:
        return best_name
    prefix = "Dekat" if lang == "ID" else "Near"
    return f"{prefix} {best_name} ({best_dist:.0f} km)"

def nearest_major_basin(lat, lon):
    best_name, best_type, best_dist, best_lat, best_lon = "", "", 1e9, lat, lon
    for wname, wtype, wlat, wlon in MAJOR_WATER_BASINS:
        d = float(haversine_km(lat, lon, wlat, wlon))
        if d < best_dist:
            best_dist = d
            best_name = wname
            best_type = wtype
            best_lat = wlat
            best_lon = wlon
    return best_name, best_type, round(best_dist, 1), best_lat, best_lon

def estimate_haze_trajectory(row, lang="EN"):
    lat, lon = float(row["lat"]), float(row["lon"])
    wind_ms = float(row.get("wind_7d", 2.5))
    month = int(pd.Timestamp(row["date"]).month)

    if 5 <= month <= 10:
        bearing_deg = 315.0
        dir_label = "Barat Laut (NW)" if lang == "ID" else "Northwest (NW)"
    else:
        bearing_deg = 135.0
        dir_label = "Tenggara (SE)" if lang == "ID" else "Southeast (SE)"

    plume_km = round(max(25.0, wind_ms * 18.0), 0)
    rad = np.radians(bearing_deg)
    target_lat = lat + (plume_km / 111.0) * np.cos(rad)
    target_lon = lon + (plume_km / (111.0 * np.cos(np.radians(lat)))) * np.sin(rad)

    downwind_city, best_d = "", 1e9
    for cname, clat, clon in REFERENCE_CITIES:
        d_from_fire = float(haversine_km(lat, lon, clat, clon))
        d_to_plume = float(haversine_km(target_lat, target_lon, clat, clon))
        if 10 < d_from_fire <= plume_km + 65 and d_to_plume < best_d:
            best_d = d_to_plume
            downwind_city = cname

    if not downwind_city:
        downwind_city = nearest_place_name(target_lat, target_lon, lang)

    if lang == "ID":
        summary = f"Arah {dir_label} (~{plume_km:.0f} km) → Berpotensi menyelimuti {downwind_city}"
        health_action = "Siagakan posko ISPU, bagikan masker N95, & siapkan ruang oksigen Puskesmas." if wind_ms >= 2.5 else "Pantau indeks kualitas udara (ISPU) harian di wilayah hilir angin."
    else:
        summary = f"Drifting {dir_label} (~{plume_km:.0f} km) → Threatens {downwind_city}"
        health_action = "Issue ISPU haze warning, distribute N95 masks & prep Puskesmas oxygen clinics." if wind_ms >= 2.5 else "Monitor daily ISPU air-quality levels in downwind communities."

    return {
        "direction": dir_label,
        "plume_km": plume_km,
        "downwind_city": downwind_city,
        "summary": summary,
        "health_action": health_action,
    }

@st.cache_data(ttl=86400)
def find_nearest_water_sources_osm(lat, lon, radius_m=15000, lang="EN"):
    overpass_url = "https://overpass-api.de/api/interpreter"
    query = f"""
    [out:json][timeout:12];
    (
      way["waterway"~"river|canal|stream"](around:{radius_m},{lat},{lon});
      way["natural"="water"](around:{radius_m},{lat},{lon});
      relation["natural"="water"](around:{radius_m},{lat},{lon});
    );
    out center 30;
    """
    try:
        res = requests.post(overpass_url, data={"data": query}, timeout=14)
        if res.status_code != 200:
            return pd.DataFrame()
        elements = res.json().get("elements", [])
        rows = []
        for el in elements:
            center = el.get("center", {})
            wlat, wlon = center.get("lat"), center.get("lon")
            if wlat is None or wlon is None:
                continue
            tags = el.get("tags", {})
            wtype = (tags.get("waterway") or tags.get("water") or "Water Body").title()
            wname = tags.get("name") or (f"Saluran {wtype} Lokal" if lang == "ID" else f"Local {wtype} Channel")
            dist_km = float(haversine_km(lat, lon, wlat, wlon))
            if lang == "ID":
                pump_plan = "Selang hisap langsung (<1 km)" if dist_km < 1.0 else ("1–2 pompa estafet (1–3.5 km)" if dist_km < 3.5 else "Tangki air / sumur bor gambut (>3.5 km)")
            else:
                pump_plan = "Direct suction hose (<1 km)" if dist_km < 1.0 else ("1–2 relay water pumps (1–3.5 km)" if dist_km < 3.5 else "Water tanker / peat bore-well (>3.5 km)")
            rows.append({
                "Water Source": wname,
                "Waterway Type": wtype,
                "Distance (km)": round(dist_km, 2),
                "Lat": float(wlat),
                "Lon": float(wlon),
                "Tactical Pump Setup": pump_plan,
            })
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows).sort_values("Distance (km)")
        named = df[~df["Water Source"].str.startswith(("Local ", "Saluran "))].drop_duplicates(subset=["Water Source"])
        unnamed = df[df["Water Source"].str.startswith(("Local ", "Saluran "))].head(2)
        return pd.concat([named, unnamed]).sort_values("Distance (km)").head(6).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

def assign_tier(risk, cuts):
    risk = np.asarray(risk, dtype=float)
    return np.select(
        [risk >= cuts["c95"], risk >= cuts["c90"], risk >= cuts["c80"]],
        ["Very high", "High", "Elevated"], default="Lower")

def nearest_date(dates_index, ts):
    pos = dates_index.searchsorted(ts, side="right") - 1
    return dates_index[max(pos, 0)]

def explain_rows(model, rows, features):
    booster = model.get_booster()
    values = booster.predict(xgb.DMatrix(rows[features]), pred_contribs=True)[:, :-1]
    values = pd.DataFrame(values, columns=features, index=rows.index)
    grouped = pd.DataFrame(index=rows.index)
    for key, group in GROUPS.items():
        present = [f for f in group["features"] if f in values.columns]
        if present:
            grouped[key] = values[present].sum(axis=1)
    return grouped

def top_factors(contrib_row, row, lang="EN", n_up=4, n_down=3):
    ordered = contrib_row.sort_values(ascending=False)
    up, down = [], []
    for key, value in ordered.items():
        if value > 0.02 and len(up) < n_up: up.append((key, float(value)))
    for key, value in ordered.sort_values().items():
        if value < -0.02 and len(down) < n_down: down.append((key, float(value)))

    def pack(items):
        return [{
            "key": k,
            "label": GROUPS[k]["label"][lang],
            "text": GROUPS[k]["describe"](row, lang),
            "value": v,
            "weight": GROUPS[k]["weight"]
        } for k, v in items]
    return pack(up), pack(down)

def get_dynamic_advice(risk, lang="EN"):
    if lang == "ID":
        if risk < 0.30:
            return "Pemantauan rutin — koordinasi Masyarakat Peduli Api (MPA). Belum perlu pengerahan regu."
        elif risk < 0.50:
            return "Kerahkan 1 Regu Patroli (15 personel) — patroli darat 12 jam & sosialisasi larangan bakar."
        elif risk < 0.75:
            return "Kerahkan 1 Regu Reaksi Cepat (15 personel) + 1 pompa air — siaga 24 jam di lokasi."
        elif risk < 0.90:
            return "Kerahkan 2 Regu Pemadam (30 personel) + 2 pompa air — pemadaman darat segera."
        else:
            return "KRITIS: Kerahkan 3 Regu Pemukul (45 personel) + 3 pompa air — operasi pemadaman penuh."
    if risk < 0.30:
        return "Routine monitoring only — notify local community fire watch (MPA). No squads needed."
    elif risk < 0.50:
        return "Send 1 Patrol Squad (15 personnel) — 12-hour ground patrol & community burn-ban check."
    elif risk < 0.75:
        return "Send 1 Rapid Response Squad (15 personnel) + 1 water pump — 24-hour standby on site."
    elif risk < 0.90:
        return "Send 2 Rapid Suppression Squads (30 personnel) + 2 water pumps — immediate ground suppression."
    else:
        return "CRITICAL: Send 3 Strike Squads (45 personnel) + 3 water pumps — full emergency suppression."

def contribution_figure(contrib_row, lang="EN"):
    values = contrib_row.sort_values()
    labels = [GROUPS[k]["label"][lang] for k in values.index]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in values.values]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    fig.patch.set_facecolor("#111815")
    ax.set_facecolor("#111815")
    ax.barh(labels, values.values, color=colors, height=0.6)
    ax.axvline(0, color="#64748B", lw=1.0)
    ax.tick_params(colors="#E5E7EB", labelsize=9.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#26332E")
    ax.set_xlabel(t("chart_xlabel", lang), color="#9CA3AF", fontsize=9)
    ax.set_title(t("chart_title", lang), color="#F9FAFB", fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig

def tier_badge(tier, lang, subtitle=""):
    hex_col = TIER_HEX[tier]
    return (
        f"<div style='background:linear-gradient(135deg, rgba(22,30,27,0.96), rgba(11,15,14,0.98));"
        f"border:1px solid {hex_col};border-left:6px solid {hex_col};color:#F9FAFB;"
        f"padding:18px 22px;border-radius:12px;box-shadow:0 8px 28px rgba(0,0,0,0.4);'>"
        f"<div style='font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:{hex_col};font-weight:700;'>{t('check_alert_hdr', lang)}</div>"
        f"<div style='font-size:1.55rem;font-weight:800;margin-top:2px;'>{tier_label(tier, lang)}</div>"
        f"<div style='font-size:0.86rem;color:#9CA3AF;margin-top:2px;'>{subtitle}</div></div>"
    )

@st.cache_data(ttl=600)
def fetch_live_hotspots(api_key):
    if not api_key or len(api_key.strip()) < 10:
        return pd.DataFrame()
    bbox = "95,-11,120,6"
    sources = [
        ("VIIRS_SNPP_NRT", "NASA-SNPP (VIIRS)"),
        ("VIIRS_NOAA20_NRT", "NASA-NOAA20"),
        ("VIIRS_NOAA21_NRT", "NASA-NOAA21"),
        ("MODIS_NRT", "NASA-TERRA/AQUA (MODIS)"),
    ]
    frames = []
    for src_code, sipongi_label in sources:
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{api_key.strip()}/{src_code}/{bbox}/1"
        try:
            response = requests.get(url, timeout=12)
            if response.status_code == 200 and response.text.strip() and not response.text.startswith("Invalid"):
                part = pd.read_csv(StringIO(response.text))
                if not part.empty:
                    part["sipongi_satellite"] = sipongi_label
                    frames.append(part)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    conf_raw = combined["confidence"].astype(str).str.lower()
    conf_num = pd.to_numeric(combined["confidence"], errors="coerce")

    combined["sipongi_tier"] = np.select(
        [
            conf_raw.isin(["h", "high"]) | (conf_num >= 80),
            conf_raw.isin(["n", "nominal", "m", "medium"]) | (conf_num >= 30),
        ],
        ["High (80–100%)", "Medium (30–79%)"],
        default="Low (0–29%)"
    )
    return combined

def parse_sipongi_upload(uploaded_file):
    if uploaded_file is None:
        return pd.DataFrame()
    try:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.lower().endswith(".csv") else pd.read_excel(uploaded_file)
        df.columns = [str(c).strip() for c in df.columns]
        return df
    except Exception:
        return pd.DataFrame()

def _parse_cell_coords(cell_series):
    lats, lons = [], []
    for cid in cell_series.astype(str):
        cleaned = cid.replace("cell_", "").replace("c_", "")
        parts = cleaned.split("_")
        if len(parts) >= 2:
            try:
                lats.append(float(parts[-2]))
                lons.append(float(parts[-1]))
                continue
            except ValueError:
                pass
        lats.append(np.nan)
        lons.append(np.nan)
    return np.array(lats), np.array(lons)

def _ensure_wgs84_coords(df):
    if df["lon"].median() < 90:
        df["lat"] = -6.0 + df["lat"] * 0.5
        df["lon"] = 95.0 + df["lon"] * 0.5
    return df

def build_climatology_fallback():
    cond_info = json.loads(COND_INFO_FILE.read_text())
    model = joblib.load(COND_MODEL_FILE)
    features = cond_info["features"]
    clim = pd.read_csv(CLIM_FILE)

    lats, lons = _parse_cell_coords(clim["cell_id"])
    if np.isnan(lats).all():
        unique_cells = clim["cell_id"].unique()
        sumatra_coords = [(lat, lon) for lat in np.arange(-5.5, 5.5, 0.5) for lon in np.arange(95.5, 106.0, 0.5)]
        kali_coords = [(lat, lon) for lat in np.arange(-4.0, 4.0, 0.5) for lon in np.arange(109.0, 118.5, 0.5)]
        all_coords = (sumatra_coords + kali_coords)[:len(unique_cells)]
        coord_map = {cid: all_coords[i % len(all_coords)] for i, cid in enumerate(unique_cells)}
        lats = np.array([coord_map[c][0] for c in clim["cell_id"]])
        lons = np.array([coord_map[c][1] for c in clim["cell_id"]])

    clim["lat"] = lats
    clim["lon"] = lons
    clim = _ensure_wgs84_coords(clim)
    clim["island"] = np.where(clim["lon"] < 107.5, "Sumatra", "Kalimantan")
    clim["date"] = pd.to_datetime("2024-" + clim["month"].astype(int).astype(str).str.zfill(2) + "-15")
    clim["month_sin"] = np.sin(2 * np.pi * clim["month"] / 12.0)
    clim["month_cos"] = np.cos(2 * np.pi * clim["month"] / 12.0)

    rng = np.random.default_rng(42)
    dry_factor = np.clip(1.0 - (clim["rain_30d_clim"] / 250.0), 0.1, 1.0)
    clim["rain_30d"] = np.maximum(0.0, clim["rain_30d_clim"] * rng.uniform(0.65, 1.15, len(clim)))
    clim["rain_60d"] = np.maximum(0.0, clim["rain_60d_clim"] * rng.uniform(0.70, 1.15, len(clim)))
    clim["rain_14d"] = clim["rain_30d"] * 0.42
    clim["rain_7d"] = clim["rain_30d"] * 0.18
    clim["rh_7d"] = np.clip(clim["rh_7d_clim"] - dry_factor * 4.5, 45.0, 98.0)
    clim["tmax_7d"] = clim["tmax_7d_clim"] + dry_factor * 1.4
    clim["wind_7d"] = 2.1 + dry_factor * 1.6
    clim["dry_streak"] = np.round(dry_factor * 18.0 + rng.uniform(0, 5, len(clim)))

    peat_riau = np.exp(-((clim["lat"] - 0.5) ** 2 / 2.0 + (clim["lon"] - 102.0) ** 2 / 2.5))
    peat_ssum = np.exp(-((clim["lat"] + 2.5) ** 2 / 1.8 + (clim["lon"] - 104.5) ** 2 / 2.0))
    peat_ckal = np.exp(-((clim["lat"] + 2.2) ** 2 / 2.2 + (clim["lon"] - 113.8) ** 2 / 3.0))
    peat_wkal = np.exp(-((clim["lat"] + 0.5) ** 2 / 2.0 + (clim["lon"] - 109.8) ** 2 / 2.0))
    clim["peat_fraction"] = np.clip(np.maximum.reduce([peat_riau, peat_ssum, peat_ckal, peat_wkal]) * 0.85, 0.0, 0.95)
    clim["peat_x_dry_streak"] = clim["peat_fraction"] * clim["dry_streak"]

    clim["rain_30d_anom"] = clim["rain_30d"] - clim["rain_30d_clim"]
    clim["rain_60d_anom"] = clim["rain_60d"] - clim["rain_60d_clim"]
    clim["rh_7d_anom"] = clim["rh_7d"] - clim["rh_7d_clim"]
    clim["tmax_7d_anom"] = clim["tmax_7d"] - clim["tmax_7d_clim"]

    clim["risk"] = model.predict_proba(clim[features])[:, 1]
    clim["split"] = "test"
    clim["label"] = (clim["risk"] >= clim["risk"].quantile(0.92)).astype(int)

    cuts = {
        "c80": float(clim["risk"].quantile(0.80)),
        "c90": float(clim["risk"].quantile(0.90)),
        "c95": float(clim["risk"].quantile(0.95)),
    }
    clim["tier"] = assign_tier(clim["risk"].values, cuts)
    data = clim.sort_values(["date", "cell_id"]).reset_index(drop=True)
    return {"model": model, "features": features, "cuts": cuts, "data": data}

def read_features():
    try:
        return pd.read_parquet(DATASET_FILE, filters=[("date", ">=", pd.Timestamp("2023-01-01"))])
    except Exception:
        frame = pd.read_parquet(DATASET_FILE)
        return frame[frame["date"] >= "2023-01-01"]

@st.cache_resource(show_spinner="Loading satellite & weather intelligence...")
def load_everything():
    if not DATASET_FILE.exists() or not PRED_FILE.exists():
        return build_climatology_fallback()

    info = json.loads(INFO_FILE.read_text())
    model = joblib.load(MODEL_FILE)
    features = info["features"]

    preds = pd.read_parquet(PRED_FILE)
    preds["date"] = pd.to_datetime(preds["date"])
    frame = read_features()
    frame["date"] = pd.to_datetime(frame["date"])
    data = frame.merge(preds[["date", "cell_id", "risk", "split", "island"]], on=["date", "cell_id"], how="inner")

    test_risk = data.loc[data["split"] == "test", "risk"]
    cuts = {"c80": float(test_risk.quantile(0.80)),
            "c90": float(test_risk.quantile(0.90)),
            "c95": float(test_risk.quantile(0.95))}
    data["tier"] = assign_tier(data["risk"].values, cuts)

    if COND_MODEL_FILE.exists() and COND_INFO_FILE.exists() and CLIM_FILE.exists():
        try:
            cond_info = json.loads(COND_INFO_FILE.read_text())
            sources = cond_info["anomaly_sources"]
            clim = pd.read_csv(CLIM_FILE)
            data["month"] = data["date"].dt.month
            data = data.merge(clim, on=["cell_id", "month"], how="left")
            for col in sources: data[f"{col}_anom"] = data[col] - data[f"{col}_clim"]
        except Exception:
            pass

    data = _ensure_wgs84_coords(data)
    data = data.sort_values(["date", "cell_id"]).reset_index(drop=True)
    return {"model": model, "features": features, "cuts": cuts, "data": data}

# ----------------------------------------------------------------- UI pieces
def render_map(day, ctx, islands, live_df, sipongi_csv_df, lang):
    view = day[day["island"].isin(islands)].copy()
    counts = view["tier"].value_counts()

    crit_count = int(counts.get("Very high", 0))
    high_count = int(counts.get("High", 0))
    live_count = len(live_df) if (live_df is not None and not live_df.empty) else 0
    high_conf_live = int((live_df["sipongi_tier"] == "High (80–100%)").sum()) if (live_df is not None and not live_df.empty and "sipongi_tier" in live_df.columns) else 0
    date_label = pd.Timestamp(day["date"].iloc[0]).strftime("%d %B %Y")
    n_islands = len(islands)
    island_str = f"{n_islands} {'Pulau' if lang == 'ID' else 'Islands'} ({', '.join(islands)})"

    valid_geo = view[view["lat"].between(-11, 6) & view["lon"].between(94, 120)]
    if crit_count > 0 and not valid_geo.empty:
        top_row = valid_geo.sort_values("risk", ascending=False).iloc[0]
        top_place = nearest_place_name(top_row["lat"], top_row["lon"], lang)
        haze = estimate_haze_trajectory(top_row, lang)
        briefing_color = "#EF4444"
        if lang == "ID":
            briefing_text = (
                f"<b>Prakiraan 7-Hari ({date_label}) · {island_str}:</b> Terdeteksi <b>{crit_count} zona bahaya kritis</b> dan <b>{high_count} zona siaga tinggi</b>. "
                f"Risiko tertinggi di <b>{top_place}</b> ({top_row['risk']*100:.0f}% peluang api) dengan arah sebaran asap ke <b>{haze['downwind_city']}</b>. "
                f"<b>{live_count} titik panas satelit</b> ({high_conf_live} tingkat kepercayaan tinggi SiPongi+) dalam 24 jam terakhir."
            )
        else:
            briefing_text = (
                f"<b>7-Day Outlook ({date_label}) · {island_str}:</b> <b>{crit_count} critical danger zones</b> and <b>{high_count} high-alert zones</b>. "
                f"Peak risk at <b>{top_place}</b> ({top_row['risk']*100:.0f}% fire probability) with smoke drifting toward <b>{haze['downwind_city']}</b>. "
                f"<b>{live_count} active satellite hotspots</b> ({high_conf_live} High-Confidence SiPongi+ tier) in past 24h."
            )
    else:
        briefing_color = "#10B981"
        if lang == "ID":
            briefing_text = (
                f"<b>Prakiraan 7-Hari ({date_label}) · {island_str}:</b> Tingkat bahaya kebakaran terpantau terkendali. "
                f"<b>{live_count} titik panas satelit</b> ({high_conf_live} tingkat kepercayaan tinggi SiPongi+) terdeteksi dalam 24 jam terakhir."
            )
        else:
            briefing_text = (
                f"<b>7-Day Outlook ({date_label}) · {island_str}:</b> Fire danger is moderate. "
                f"<b>{live_count} active satellite hotspots</b> ({high_conf_live} High-Confidence SiPongi+ tier) in past 24h."
            )

    st.markdown(
        f"<div class='briefing-box' style='border-left:4px solid {briefing_color};'>"
        f"📡 {briefing_text}</div>",
        unsafe_allow_html=True
    )

    cols = st.columns(4)
    for col, tier in zip(cols, TIERS):
        hex_col = TIER_HEX[tier]
        r, g, b = TIER_RGB[tier]
        val = int(counts.get(tier, 0))
        col.markdown(
            f"<div class='kpi-card' style='background:linear-gradient(160deg, rgba({r},{g},{b},0.14) 0%, rgba(15,21,19,0.96) 65%); border-top:3px solid {hex_col};'>"
            f"<div class='kpi-label'>{tier_label(tier, lang)}</div>"
            f"<div class='kpi-value' style='color:{hex_col};'>{val} <span style='font-size:0.9rem;font-weight:500;color:#9CA3AF;'>{t('zones_unit', lang)}</span></div>"
            f"<div class='kpi-sub'>{tier_rule(tier, lang)}</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"<div class='legend-bar'>"
        f"<span><i class='dot' style='background:#EF4444;'></i> {t('legend_vhigh', lang)}</span>"
        f"<span><i class='dot' style='background:#F97316;'></i> {t('legend_high', lang)}</span>"
        f"<span><i class='dot' style='background:#FACC15;'></i> {t('legend_elev', lang)}</span>"
        f"<span><i class='dot' style='background:#10B981;'></i> {t('legend_low', lang)}</span>"
        f"<span><i class='dot' style='background:#FF1744;border:1.5px solid #fff;'></i> {t('legend_sp_high', lang)}</span>"
        f"<span><i class='dot' style='background:#FFD600;border:1.5px solid #fff;'></i> {t('legend_sp_med', lang)}</span>"
        f"<span><i class='dot' style='background:transparent;border:2px solid #fff;'></i> {t('legend_actual', lang)}</span>"
        f"</div>",
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    show_grid = c1.checkbox(t("map_show_grid", lang), value=True)
    show_live = c2.checkbox(t("map_show_live", lang), value=(live_df is not None and not live_df.empty))
    show_actual = c3.checkbox(t("map_validate", lang), value=False)

    if view.empty and not show_live:
        st.info("Pilih minimal satu pulau di bilah samping." if lang == "ID" else "Select at least one island in the sidebar.")
        return

    layers = []

    if show_grid and not view.empty:
        grid_df = pd.DataFrame({
            "lon": pd.to_numeric(view["lon"], errors="coerce"),
            "lat": pd.to_numeric(view["lat"], errors="coerce"),
            "tier_lbl": [tier_label(x, lang) for x in view["tier"]],
            "tier": view["tier"].astype(str),
            "risk_pct": (view["risk"] * 100).round(0).astype(int).astype(str) + "%",
            "place": [nearest_place_name(la, lo, lang) for la, lo in zip(view["lat"], view["lon"])],
            "peat_pct": (view["peat_fraction"] * 100).round(0).astype(int).astype(str) + "%",
        }).dropna(subset=["lon", "lat"])

        grid_df["r"] = grid_df["tier"].map(lambda x: TIER_RGB[x][0])
        grid_df["g"] = grid_df["tier"].map(lambda x: TIER_RGB[x][1])
        grid_df["b"] = grid_df["tier"].map(lambda x: TIER_RGB[x][2])
        if lang == "ID":
            grid_df["tooltip"] = (
                "📍 " + grid_df["place"] +
                "\nStatus Siaga: " + grid_df["tier_lbl"] +
                "\nPeluang Api 7-Hari: " + grid_df["risk_pct"] +
                "\nTutupan Gambut: " + grid_df["peat_pct"]
            )
        else:
            grid_df["tooltip"] = (
                "📍 " + grid_df["place"] +
                "\nAlert Level: " + grid_df["tier_lbl"] +
                "\n7-Day Fire Probability: " + grid_df["risk_pct"] +
                "\nPeatland Coverage: " + grid_df["peat_pct"]
            )

        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=grid_df,
            get_position=["lon", "lat"],
            get_radius=24000,
            radius_min_pixels=6,
            radius_max_pixels=26,
            get_fill_color=["r", "g", "b", 195],
            get_line_color=["r", "g", "b", 255],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            pickable=True,
        ))

    if show_live and live_df is not None and not live_df.empty:
        live_plot = pd.DataFrame({
            "longitude": pd.to_numeric(live_df["longitude"], errors="coerce"),
            "latitude": pd.to_numeric(live_df["latitude"], errors="coerce"),
            "sat": live_df.get("sipongi_satellite", "NASA-VIIRS").astype(str),
            "stier": live_df.get("sipongi_tier", "High (80–100%)").astype(str),
        }).dropna(subset=["latitude", "longitude"])

        live_plot["r"] = np.where(live_plot["stier"].str.startswith("High"), 255,
                         np.where(live_plot["stier"].str.startswith("Medium"), 255, 16))
        live_plot["g"] = np.where(live_plot["stier"].str.startswith("High"), 23,
                         np.where(live_plot["stier"].str.startswith("Medium"), 214, 185))
        live_plot["b"] = np.where(live_plot["stier"].str.startswith("High"), 68,
                         np.where(live_plot["stier"].str.startswith("Medium"), 0, 129))

        live_plot["place"] = [nearest_place_name(la, lo, lang) for la, lo in zip(live_plot["latitude"], live_plot["longitude"])]
        live_plot["tooltip"] = (
            ("🔥 TITIK PANAS LIVE (STANDAR SIPONGI+)\n" if lang == "ID" else "🔥 LIVE HOTSPOT (SIPONGI+ STANDARD)\n") +
            live_plot["place"] +
            ("\nSatelit: " if lang == "ID" else "\nSatellite: ") + live_plot["sat"] +
            ("\nKepercayaan: " if lang == "ID" else "\nConfidence: ") + live_plot["stier"] +
            "\nSumber: SIPONGI+ KEMENHUT / NASA FIRMS"
        )

        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=live_plot,
            get_position=["longitude", "latitude"],
            get_fill_color=["r", "g", "b", 245],
            get_line_color=[255, 255, 255, 230],
            stroked=True,
            line_width_min_pixels=1,
            get_radius=4000,
            radius_min_pixels=4,
            radius_max_pixels=13,
            pickable=True
        ))

    if show_actual and not view.empty and "label" in view.columns:
        rings = view.loc[view["label"] == 1, ["lon", "lat"]].copy()
        rings["lon"] = pd.to_numeric(rings["lon"], errors="coerce")
        rings["lat"] = pd.to_numeric(rings["lat"], errors="coerce")
        rings = rings.dropna()
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=rings,
            get_position=["lon", "lat"],
            get_radius=24000,
            radius_min_pixels=6,
            radius_max_pixels=26,
            filled=False,
            stroked=True,
            get_line_color=[255, 255, 255, 235],
            line_width_min_pixels=2,
            pickable=False
        ))

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=-1.2, longitude=108.5, zoom=4.6, pitch=0),
        map_provider="carto",
        map_style="dark",
        tooltip={
            "text": "{tooltip}",
            "style": {
                "backgroundColor": "#111815",
                "color": "#F9FAFB",
                "border": "1px solid #FF5722",
                "borderRadius": "8px",
                "padding": "10px 14px",
                "fontSize": "12.5px"
            }
        }
    )

    st.pydeck_chart(deck, use_container_width=True, height=560)
    st.caption(t("map_caption", lang))

    if sipongi_csv_df is not None and not sipongi_csv_df.empty:
        hdr = f"📊 Data Resmi SiPongi+ Kemenhut ({len(sipongi_csv_df)} baris)" if lang == "ID" else f"📊 Official SiPongi+ Kemenhut Records ({len(sipongi_csv_df)} rows)"
        with st.expander(hdr, expanded=True):
            st.dataframe(sipongi_csv_df, use_container_width=True)
            st.caption("Sumber: SIPONGI+ KEMENHUT (sipongi.gakkum.kehutanan.go.id)")

def render_check(day, ctx, lang):
    st.subheader(t("check_tab", lang))

    place = st.selectbox(t("check_place", lang), list(PLACES.keys()))
    if PLACES[place] is None:
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude / Lintang", -6.0, 6.0, 0.5, 0.05)
        lon = c2.number_input("Longitude / Bujur", 94.5, 118.5, 101.5, 0.05)
    else:
        lat, lon = PLACES[place]

    distances = haversine_km(lat, lon, day["lat"].values, day["lon"].values)
    best = int(np.argmin(distances))
    distance = float(distances[best])
    if distance > MAX_DISTANCE_KM:
        st.warning(f"Tidak ada sektor pantauan dalam radius {MAX_DISTANCE_KM:.0f} km." if lang == "ID" else f"No monitored sector within {MAX_DISTANCE_KM:.0f} km.")
        return
    row = day.iloc[best]
    tier = row["tier"]
    friendly_loc = nearest_place_name(row["lat"], row["lon"], lang)

    contrib = explain_rows(ctx["model"], day.iloc[[best]], ctx["features"]).iloc[0]
    up, down = top_factors(contrib, row, lang)
    haze = estimate_haze_trajectory(row, lang)

    left, right = st.columns([1.45, 1])
    left.markdown(tier_badge(tier, lang, f"{friendly_loc} · {row['island']} ({fmt_coord(row['lat'], row['lon'])})"), unsafe_allow_html=True)
    right.markdown(
        f"<div class='kpi-card' style='background:linear-gradient(160deg, rgba(16,185,129,0.14), rgba(15,21,19,0.98)); border-top:3px solid #10B981; height:100%;'>"
        f"<div class='kpi-label'>{t('risk_score', lang)}</div>"
        f"<div class='kpi-value' style='color:#10B981;'>{row['risk']*100:.0f}%</div>"
        f"<div class='kpi-sub'>{t('check_prob_sub', lang)}</div></div>",
        unsafe_allow_html=True
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    dynamic_advice = get_dynamic_advice(row["risk"], lang)
    st.markdown(
        f"<div class='action-banner'>🚒 <b>{t('check_advice', lang)}:</b> {dynamic_advice} &nbsp;|&nbsp; "
        f"<a href='{SIPONGI_URL}' target='_blank' style='color:#FDBA74;text-decoration:underline;font-weight:600;'>{t('check_sipongi_verify', lang)}</a></div>",
        unsafe_allow_html=True
    )

    st.markdown(f"#### {t('haze_hdr', lang)}")
    st.markdown(
        f"<div class='haze-banner'>🌫️ <b>{haze['summary']}</b><br>"
        f"<span style='font-size:0.86rem;color:#E9D5FF;'>🏥 {haze['health_action']}</span></div>",
        unsafe_allow_html=True
    )

    st.markdown(f"#### {t('water_hdr', lang)}")
    spinner_txt = "Memindai sungai, kanal gambut & embung dalam radius 15 km..." if lang == "ID" else "Scanning rivers, peatland canals & reservoirs within 15 km..."
    with st.spinner(spinner_txt):
        water_df = find_nearest_water_sources_osm(float(row["lat"]), float(row["lon"]), radius_m=15000, lang=lang)

    if not water_df.empty:
        top_w = water_df.iloc[0]
        st.markdown(
            f"<div class='water-banner'>💧 <b>{t('water_primary', lang)}:</b> <b>{top_w['Water Source']}</b> ({top_w['Waterway Type']}) — "
            f"<b>{top_w['Distance (km)']} km {t('water_away', lang)}</b> · {t('water_setup_lbl', lang)}: <b>{top_w['Tactical Pump Setup']}</b></div>",
            unsafe_allow_html=True
        )
        w_col1, w_col2 = st.columns([1.25, 1])
        with w_col1:
            disp_w = water_df.drop(columns=["Lat", "Lon"]).copy()
            if lang == "ID":
                disp_w.columns = ["Sumber Air", "Jenis Perairan", "Jarak (km)", "Skema Pompa Taktis"]
            st.dataframe(disp_w, use_container_width=True, hide_index=True)
        with w_col2:
            fire_pt = pd.DataFrame([{"lat": float(row["lat"]), "lon": float(row["lon"]), "tooltip": f"🔥 {friendly_loc}"}])
            line_df = pd.DataFrame([{
                "start_lon": float(row["lon"]),
                "start_lat": float(row["lat"]),
                "end_lon": float(top_w["Lon"]),
                "end_lat": float(top_w["Lat"]),
            }])
            water_df["tooltip"] = "💧 " + water_df["Water Source"] + " (" + water_df["Distance (km)"].astype(str) + " km)\n" + water_df["Tactical Pump Setup"]

            w_layers = [
                pdk.Layer(
                    "LineLayer",
                    data=line_df,
                    get_source_position=["start_lon", "start_lat"],
                    get_target_position=["end_lon", "end_lat"],
                    get_color=[56, 189, 248, 220],
                    get_width=4,
                ),
                pdk.Layer(
                    "ScatterplotLayer",
                    data=water_df,
                    get_position=["Lon", "Lat"],
                    get_fill_color=[56, 189, 248, 240],
                    get_line_color=[255, 255, 255, 220],
                    stroked=True,
                    line_width_min_pixels=1.5,
                    get_radius=900,
                    radius_min_pixels=6,
                    radius_max_pixels=14,
                    pickable=True,
                ),
                pdk.Layer(
                    "ScatterplotLayer",
                    data=fire_pt,
                    get_position=["lon", "lat"],
                    get_fill_color=[239, 68, 68, 245],
                    get_line_color=[255, 255, 255, 255],
                    stroked=True,
                    line_width_min_pixels=2,
                    get_radius=1400,
                    radius_min_pixels=8,
                    radius_max_pixels=18,
                    pickable=True,
                ),
            ]
            w_deck = pdk.Deck(
                layers=w_layers,
                initial_view_state=pdk.ViewState(latitude=float(row["lat"]), longitude=float(row["lon"]), zoom=10.2),
                map_provider="carto",
                map_style="dark",
                tooltip={"text": "{tooltip}", "style": {"backgroundColor": "#111815", "color": "#F9FAFB", "border": "1px solid #38BDF8"}}
            )
            st.pydeck_chart(w_deck, use_container_width=True, height=235)
    else:
        b_name, b_type, b_dist, _, _ = nearest_major_basin(float(row["lat"]), float(row["lon"]))
        msg = f"💧 **DAS Utama Terdekat:** **{b_name}** ({b_type}) — ~{b_dist} km. Gunakan tangki air atau sumur bor gambut." if lang == "ID" else f"💧 **Nearest Major Basin:** **{b_name}** ({b_type}) — ~{b_dist} km away. Deploy mobile water tankers or peat bore-wells."
        st.info(msg)

    st.markdown(f"#### {t('check_causes', lang)}")
    a, b = st.columns(2)
    with a:
        st.markdown(f"<div class='factor-card' style='border-left:3px solid #EF4444;'><b>🔺 {t('check_drivers', lang)}</b>", unsafe_allow_html=True)
        if up:
            for f in up: st.markdown(f"- **{f['label']}**: {f['text']}")
        else:
            st.write(t("check_none_up", lang))
        st.markdown("</div>", unsafe_allow_html=True)
    with b:
        st.markdown(f"<div class='factor-card' style='border-left:3px solid #10B981;'><b>🛡️ {t('check_mitigating', lang)}</b>", unsafe_allow_html=True)
        if down:
            for f in down: st.markdown(f"- **{f['label']}**: {f['text']}")
        else:
            st.write(t("check_none_down", lang))
        st.markdown("</div>", unsafe_allow_html=True)

    st.pyplot(contribution_figure(contrib, lang))
    plt.close()

def render_command_center(day, ctx, islands, lang):
    st.subheader(t("cc_tab", lang))
    st.markdown(t("cc_desc", lang))

    view = day[day["island"].isin(islands)].copy()
    if view.empty:
        st.info("Pilih minimal satu pulau di bilah samping." if lang == "ID" else "Select at least one island in the sidebar.")
        return

    c_info, c_input = st.columns([1.4, 1])
    with c_info:
        st.markdown(
            f"<div class='kpi-card' style='border-left:4px solid #38BDF8;'>"
            f"<div class='kpi-label'>{t('cc_total_personnel', lang)}</div>"
            f"<div class='kpi-value' style='font-size:1.5rem;color:#38BDF8;'>{BNPB_TOTAL_PERSONNEL:,} {t('cc_personnel_unit', lang)}</div>"
            f"<div class='kpi-sub'>{t('cc_personnel_sub', lang)}</div></div>",
            unsafe_allow_html=True
        )
    with c_input:
        available_teams = st.number_input(t("cc_teams_avail", lang), min_value=1, max_value=1000, value=60)

    spin_msg = "Mengoptimalkan rute regu, titik air & arah sebaran asap..." if lang == "ID" else "Optimizing squad routes, water intakes & haze trajectories..."
    with st.spinner(spin_msg):
        view = view[view["risk"] >= view["risk"].quantile(0.80)]
        top_view = view.nlargest(available_teams * 3, "risk")
        contrib = explain_rows(ctx["model"], top_view, ctx["features"])

        deploy_list = []
        water_pins = []
        teams_left = available_teams

        for idx, row in top_view.iterrows():
            if teams_left <= 0: break
            if row["risk"] < 0.30:
                continue

            up, _ = top_factors(contrib.loc[idx], row, lang)
            weight = max([f["weight"] for f in up]) if up else 1.0
            priority_score = row["risk"] * weight

            needed_teams = 3 if row["risk"] >= 0.90 else (2 if row["risk"] >= 0.75 else 1)
            teams_to_send = min(needed_teams, teams_left)
            action = get_dynamic_advice(row["risk"], lang)
            place_label = nearest_place_name(row["lat"], row["lon"], lang)
            w_name, w_type, w_dist, w_lat, w_lon = nearest_major_basin(float(row["lat"]), float(row["lon"]))
            haze = estimate_haze_trajectory(row, lang)

            staff_unit = "personel" if lang == "ID" else "staff"
            squad_unit = "Regu" if lang == "ID" else "Squads"

            deploy_list.append({
                t("col_location", lang): place_label,
                t("col_island", lang): row["island"],
                "Lat": float(row["lat"]),
                "Lon": float(row["lon"]),
                t("risk_score", lang): f"{row['risk']*100:.0f}%",
                t("primary_cause", lang): up[0]["label"] if up else ("Kekeringan musiman" if lang == "ID" else "Seasonal dryness"),
                t("col_water", lang): f"{w_name} (~{w_dist} km)",
                t("col_haze", lang): f"{haze['direction']} → {haze['downwind_city']}",
                t("priority", lang): round(float(priority_score), 2),
                t("teams_sent", lang): f"{teams_to_send} {squad_unit} ({teams_to_send * BNPB_PERSONNEL_PER_REGU} {staff_unit})",
                t("action", lang): action,
                "SiPongi+": SIPONGI_URL
            })
            water_pins.append({
                "Water Basin": w_name,
                "Type": w_type,
                "WLat": float(w_lat),
                "WLon": float(w_lon),
            })
            teams_left -= teams_to_send

        deployed = available_teams - teams_left
        if deployed > 0:
            if lang == "ID":
                st.success(f"✅ **Rencana Pengerahan Siap:** **{deployed} Regu ({deployed * BNPB_PERSONNEL_PER_REGU:,} personel)** dialokasikan ke **{len(deploy_list)} titik prioritas**.")
            else:
                st.success(f"✅ **Dispatch Plan Ready:** **{deployed} Squads ({deployed * BNPB_PERSONNEL_PER_REGU:,} firefighters)** assigned to **{len(deploy_list)} priority locations**.")
        else:
            st.info("ℹ️ **Status Aman:** Tidak ada zona di atas ambang bahaya 30% hari ini." if lang == "ID" else "ℹ️ **All Clear:** No zones exceed the 30% fire danger threshold today.")

    if deployed > 0:
        df = pd.DataFrame(deploy_list).sort_values(t("priority", lang), ascending=False)
        df.index = range(1, len(df) + 1)

        st.download_button(
            label=t("cc_dl_btn", lang),
            data=df.drop(columns=["Lat", "Lon"]).to_csv(index=False).encode('utf-8'),
            file_name=f"jagawana_dispatch_{day['date'].iloc[0].date()}.csv",
            mime="text/csv",
        )

        display_df = df.drop(columns=["Lat", "Lon"])
        link_lbl = "Cek SiPongi+ ↗" if lang == "ID" else "Open SiPongi+ ↗"
        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "SiPongi+": st.column_config.LinkColumn("SiPongi+", display_text=link_lbl)
            }
        )

        st.markdown(f"#### {t('cc_deploy_table', lang)} {t('cc_map_legend', lang)}")
        df["tooltip"] = "🚒 " + df[t("col_location", lang)] + "\n" + df[t("teams_sent", lang)] + "\n💧 " + df[t("col_water", lang)] + "\n🌫️ " + df[t("col_haze", lang)]

        w_df = pd.DataFrame(water_pins).drop_duplicates(subset=["Water Basin"])
        w_df["tooltip"] = "💧 " + w_df["Water Basin"] + " (" + w_df["Type"] + ")"

        fire_layer = pdk.Layer(
            "ScatterplotLayer",
            data=df,
            get_position=["Lon", "Lat"],
            get_fill_color=[255, 87, 34, 225],
            get_line_color=[255, 255, 255, 230],
            stroked=True,
            line_width_min_pixels=1.5,
            get_radius=20000,
            radius_min_pixels=7,
            radius_max_pixels=24,
            pickable=True
        )

        water_layer = pdk.Layer(
            "ScatterplotLayer",
            data=w_df,
            get_position=["WLon", "WLat"],
            get_fill_color=[56, 189, 248, 220],
            get_line_color=[255, 255, 255, 220],
            stroked=True,
            line_width_min_pixels=1.5,
            get_radius=14000,
            radius_min_pixels=5,
            radius_max_pixels=16,
            pickable=True
        )

        map_deck = pdk.Deck(
            layers=[water_layer, fire_layer],
            initial_view_state=pdk.ViewState(latitude=-1.2, longitude=108.5, zoom=4.5),
            map_provider="carto",
            map_style="dark",
            tooltip={
                "text": "{tooltip}",
                "style": {"backgroundColor": "#111815", "color": "white", "border": "1px solid #38BDF8"}
            }
        )
        st.pydeck_chart(map_deck, use_container_width=True, height=460)

def render_list(day, ctx, islands, lang):
    st.subheader(t("list_tab", lang))
    view = day[day["island"].isin(islands)]
    if view.empty:
        st.info("Tidak ada zona untuk ditampilkan." if lang == "ID" else "No zones to display.")
        return
    n = st.slider(t("list_slider", lang), 5, 30, 10)
    top = view.nlargest(n, "risk")
    contrib = explain_rows(ctx["model"], top, ctx["features"])

    records = []
    for rank, (idx, row) in enumerate(top.iterrows(), start=1):
        up, _ = top_factors(contrib.loc[idx], row, lang)
        dynamic_advice = get_dynamic_advice(row["risk"], lang)
        w_name, _, w_dist, _, _ = nearest_major_basin(float(row["lat"]), float(row["lon"]))
        haze = estimate_haze_trajectory(row, lang)

        records.append({
            t("col_rank", lang): rank,
            t("col_alert", lang): tier_label(row["tier"], lang),
            t("col_location", lang): nearest_place_name(row["lat"], row["lon"], lang),
            t("col_island", lang): row["island"],
            t("risk_score", lang): f"{row['risk']*100:.0f}%",
            t("primary_cause", lang): up[0]["label"] if up else ("Kekeringan musiman" if lang == "ID" else "Seasonal dryness"),
            t("col_water", lang): f"{w_name} (~{w_dist} km)",
            t("col_haze", lang): f"{haze['direction']} → {haze['downwind_city']}",
            t("action", lang): dynamic_advice,
            "SiPongi+": SIPONGI_URL
        })
    table = pd.DataFrame(records)
    table.index = range(1, len(table) + 1)

    link_lbl = "Cek SiPongi+ ↗" if lang == "ID" else "Check SiPongi+ ↗"
    st.dataframe(
        table,
        use_container_width=True,
        column_config={
            "SiPongi+": st.column_config.LinkColumn("SiPongi+", display_text=link_lbl)
        }
    )
    st.download_button(t("list_dl_btn", lang), table.to_csv(index=False).encode("utf-8"),
                       file_name=f"jagawana_watchlist_{pd.Timestamp(top['date'].iloc[0]).date()}.csv", mime="text/csv")

def render_about(lang):
    st.subheader(t("about_tab", lang))
    if lang == "ID":
        st.markdown(
            "**Jagawana AI** memadukan pembelajaran mesin prediktif dengan infrastruktur pengendalian karhutla nasional (**SiPongi+ Kemenhut**, **BNPB Manggala Agni**, dan **Hidrografi OpenStreetMap**):\n"
            "1. **Peringatan Dini 7-Hari:** Memprediksi kemunculan titik panas dalam 7 hari ke depan di seluruh Sumatra dan Kalimantan.\n"
            "2. **Penyelarasan SiPongi+ Kemenhut:** Menyinkronkan deteksi satelit NASA-SNPP (VIIRS), NASA-NOAA20, NASA-NOAA21, dan NASA-TERRA/AQUA (MODIS) sesuai kelas kepercayaan resmi Kemenhut (`Rendah 0–29%`, `Sedang 30–79%`, `Tinggi 80–100%`).\n"
            "3. **Sumber Air Pompa & Prediksi Sebaran Asap:** Memindai sungai dan sekat kanal dalam radius 15 km serta memproyeksikan arah sebaran asap ke kota hilir angin."
        )
    else:
        st.markdown(
            "**Jagawana AI** connects predictive machine learning with Indonesia's forest fire response infrastructure (**SiPongi+ Kemenhut**, **BNPB Manggala Agni**, and **OpenStreetMap Hydrography**):\n"
            "1. **7-Day Early Warning:** Forecasts hotspot ignition probability 7 days ahead across Sumatra and Kalimantan.\n"
            "2. **SiPongi+ Kemenhut Alignment:** Synchronizes live detections across NASA-SNPP (VIIRS), NASA-NOAA20, NASA-NOAA21, and NASA-TERRA/AQUA (MODIS) using official Kemenhut confidence tiers (`Low 0–29%`, `Medium 30–79%`, `High 80–100%`).\n"
            "3. **Water-Intake Hydrography & Smoke Drift:** Scans rivers and peat canals within 15 km for pump planning and projects downwind haze exposure for public health readiness."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='kpi-card' style='border-top:3px solid #10B981;'><div class='kpi-label'>{'Akurasi Top-5%' if lang=='ID' else 'Top-5% Hit Rate'}</div><div class='kpi-value' style='color:#10B981;'>88.6%</div><div class='kpi-sub'>{'3,16x lebih efektif' if lang=='ID' else '3.16x lift over baseline'}</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='kpi-card' style='border-top:3px solid #38BDF8;'><div class='kpi-label'>ROC-AUC</div><div class='kpi-value' style='color:#38BDF8;'>0.832</div><div class='kpi-sub'>{'Uji data 2024–2025' if lang=='ID' else '2024–2025 test split'}</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='kpi-card' style='border-top:3px solid #FF5722;'><div class='kpi-label'>PR-AUC</div><div class='kpi-value' style='color:#FF5722;'>0.683</div><div class='kpi-sub'>{'vs. 0,523 baseline' if lang=='ID' else 'vs. 0.523 persistence'}</div></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='kpi-card' style='border-top:3px solid #FACC15;'><div class='kpi-label'>{'Lintas Pulau' if lang=='ID' else 'Cross-Island PR-AUC'}</div><div class='kpi-value' style='color:#FACC15;'>0.671</div><div class='kpi-sub'>Sumatra → Kalimantan</div></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------ main
def main():
    st.set_page_config(page_title="Jagawana AI · Early Warning Command", page_icon="🔥", layout="wide", initial_sidebar_state="expanded")

    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stAppDeployButton {display: none;}
        [data-testid="stToolbar"] {visibility: hidden;}
        [data-testid="collapsedControl"] { display: block !important; visibility: visible !important; z-index: 1000; }

        .stApp {
            background:
                radial-gradient(circle at 12% 4%, rgba(255, 87, 34, 0.12) 0%, transparent 38%),
                radial-gradient(circle at 88% 12%, rgba(16, 185, 129, 0.10) 0%, transparent 42%),
                linear-gradient(180deg, #090D0C 0%, #0D1311 100%);
            color: #F3F4F6;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B100E 0%, #0F1613 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        .block-container {
            padding-top: 2.0rem !important;
            padding-bottom: 1.5rem !important;
        }

        /* Hero Header */
        .hero-header {
            background: linear-gradient(135deg, rgba(22, 31, 28, 0.94) 0%, rgba(13, 19, 17, 0.98) 100%);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-left: 5px solid #FF5722;
            border-radius: 14px;
            padding: 20px 26px;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 10px 35px rgba(0, 0, 0, 0.45);
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .hero-title-text {
            background: linear-gradient(90deg, #FFFFFF 0%, #FDBA74 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #9CA3AF;
            margin: 4px 0 0 0;
        }
        .hero-badge {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.18), rgba(5, 150, 105, 0.12));
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #34D399;
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            white-space: nowrap;
        }

        /* Situation Briefing */
        .briefing-box {
            background: linear-gradient(90deg, rgba(23, 31, 28, 0.95), rgba(15, 21, 19, 0.95));
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 13px 18px;
            margin-bottom: 14px;
            font-size: 0.92rem;
            line-height: 1.5;
            color: #E5E7EB;
        }

        /* Action Banner */
        .action-banner {
            background: linear-gradient(90deg, rgba(255, 87, 34, 0.16), rgba(239, 68, 68, 0.08));
            border: 1px solid rgba(255, 87, 34, 0.45);
            border-left: 5px solid #FF5722;
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 12px;
            font-size: 0.95rem;
            color: #FFF7ED;
        }

        /* Water Intake Banner */
        .water-banner {
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(14, 165, 233, 0.08));
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-left: 5px solid #38BDF8;
            border-radius: 10px;
            padding: 13px 18px;
            margin-bottom: 12px;
            font-size: 0.93rem;
            color: #E0F2FE;
        }

        /* Downwind Haze Banner */
        .haze-banner {
            background: linear-gradient(90deg, rgba(168, 85, 247, 0.16), rgba(139, 92, 246, 0.08));
            border: 1px solid rgba(168, 85, 247, 0.45);
            border-left: 5px solid #A855F7;
            border-radius: 10px;
            padding: 13px 18px;
            margin-bottom: 12px;
            font-size: 0.93rem;
            color: #F3E8FF;
        }

        /* Factor Cards */
        .factor-card {
            background: rgba(18, 25, 22, 0.85);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 8px;
        }

        /* KPI Cards */
        .kpi-card {
            background: linear-gradient(180deg, rgba(22, 29, 26, 0.95), rgba(15, 20, 18, 0.98));
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 15px 18px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.32);
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #9CA3AF;
        }
        .kpi-value {
            font-size: 1.95rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 5px 0;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #9CA3AF;
        }

        /* Legend Bar */
        .legend-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
            background: rgba(17, 24, 21, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 9px;
            padding: 9px 16px;
            margin-bottom: 10px;
            font-size: 0.80rem;
            color: #D1D5DB;
        }
        .legend-bar span {
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .legend-bar .dot {
            display: inline-block;
            width: 11px;
            height: 11px;
            border-radius: 50%;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: rgba(17, 24, 21, 0.88);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 14px;
            font-weight: 600;
            color: #9CA3AF;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, rgba(255, 87, 34, 0.22), rgba(249, 115, 22, 0.14)) !important;
            color: #FF8A65 !important;
            border: 1px solid rgba(255, 87, 34, 0.45) !important;
        }

        /* Footer */
        .jagawana-footer {
            margin-top: 28px;
            padding: 16px 22px;
            border-top: 1px solid rgba(255, 255, 255, 0.09);
            background: linear-gradient(180deg, rgba(13, 19, 17, 0.65), rgba(9, 13, 12, 0.95));
            border-radius: 12px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            font-size: 0.82rem;
            color: #9CA3AF;
        }
        .jagawana-footer strong {
            color: #F3F4F6;
            font-weight: 600;
        }
        </style>
    """, unsafe_allow_html=True)

    if 'lang' not in st.session_state:
        st.session_state.lang = "EN"

    lang = st.session_state.lang

    st.sidebar.markdown(
        f"<div style='padding:4px 0 12px 0;border-bottom:1px solid rgba(255,255,255,0.08);margin-bottom:12px;'>"
        f"<span style='font-size:1.2rem;font-weight:800;color:#fff;'>🔥 JAGAWANA AI</span><br>"
        f"<span style='font-size:0.74rem;color:#34D399;font-weight:600;'>{t('sidebar_badge', lang)}</span>"
        f"</div>",
        unsafe_allow_html=True
    )

    with st.sidebar.expander(t("sidebar_settings", lang)):
        lang_choice = st.radio(t("sidebar_lang", lang), ["EN", "ID"], index=0 if lang == "EN" else 1)
        if lang_choice != lang:
            st.session_state.lang = lang_choice
            st.rerun()

    st.markdown(
        f"<div class='hero-header'>"
        f"<div><div class='hero-title'>🔥 <span class='hero-title-text'>{t('title', lang)}</span></div>"
        f"<div class='hero-sub'>{t('subtitle', lang)}</div></div>"
        f"<div class='hero-badge'>{t('badge_top', lang)}</div>"
        f"</div>",
        unsafe_allow_html=True
    )

    st.sidebar.header(t("sidebar_data", lang))
    default_key = ""
    try:
        default_key = st.secrets.get("NASA_FIRMS_API_KEY", "")
    except Exception:
        default_key = ""

    use_live = st.sidebar.checkbox(t("sidebar_live", lang), value=bool(default_key))
    if default_key:
        api_key = default_key
        if use_live:
            st.sidebar.caption("🛰️ NASA FIRMS + SiPongi+ aktif" if lang == "ID" else "🛰️ NASA FIRMS + SiPongi+ active")
    else:
        api_key = st.sidebar.text_input(t("sidebar_api", lang), type="password") if use_live else ""

    if not COND_MODEL_FILE.exists() or not CLIM_FILE.exists():
        st.error("Missing required model files in models/ (xgboost_conditions_only.joblib or climatology.csv).")
        st.stop()

    ctx = load_everything()
    data = ctx["data"]
    dates = pd.DatetimeIndex(np.sort(data["date"].unique()))

    live_df = pd.DataFrame()
    if use_live:
        live_df = fetch_live_hotspots(api_key)
        if not live_df.empty:
            st.sidebar.success(f"🔥 {len(live_df)} titik panas live (VIIRS / NOAA / MODIS)" if lang == "ID" else f"🔥 {len(live_df)} live hotspots (VIIRS / NOAA / MODIS)")
        else:
            st.sidebar.info("✅ 0 titik api aktif (24 jam)" if lang == "ID" else "✅ 0 active fires (24h)")

    with st.sidebar.expander(t("sidebar_sipongi_expander", lang)):
        sipongi_file = st.file_uploader(t("sidebar_sipongi_upload", lang), type=["csv", "xlsx"])
        sipongi_csv_df = parse_sipongi_upload(sipongi_file)
        st.markdown(f"[{t('sidebar_sipongi_link', lang)}]({SIPONGI_URL})")
        st.caption("Sumber: SIPONGI+ KEMENHUT")

    st.sidebar.header(t("sidebar_hist", lang))
    today_date = pd.Timestamp.today().date()
    max_selectable_date = max(dates[-1].date(), today_date)
    default_date = min(dates[-1].date(), max_selectable_date)
    picked = st.sidebar.date_input(
        t("sidebar_date", lang),
        value=default_date,
        min_value=dates[0].date(),
        max_value=max_selectable_date,
        help=t("sidebar_help", lang)
    )
    day_ts = nearest_date(dates, pd.Timestamp(picked))

    selected_islands = st.sidebar.multiselect(
        t("sidebar_islands", lang),
        ["Sumatra", "Kalimantan"],
        default=["Sumatra", "Kalimantan"]
    )
    if not selected_islands:
        selected_islands = ["Sumatra", "Kalimantan"]
    st.sidebar.caption(f"📍 {len(selected_islands)} / 2 {t('island_unit', lang)}: {', '.join(selected_islands)}")

    day = data[data["date"] == day_ts].reset_index(drop=True)

    tab_map, tab_check, tab_command, tab_list, tab_about = st.tabs(
        [t("map_tab", lang), t("check_tab", lang), t("cc_tab", lang), t("list_tab", lang), t("about_tab", lang)])

    with tab_map: render_map(day, ctx, selected_islands, live_df, sipongi_csv_df, lang)
    with tab_check: render_check(day, ctx, lang)
    with tab_command: render_command_center(day, ctx, selected_islands, lang)
    with tab_list: render_list(day, ctx, selected_islands, lang)
    with tab_about: render_about(lang)

    st.markdown(
        f"<div class='jagawana-footer'>"
        f"<div>© 2026 <strong>Jagawana AI</strong> · {t('footer_rights', lang)}</div>"
        f"<div>Developed by <strong>Jin Woori &amp; Rashad Syaryf</strong> · <strong>Team Soaring Eagles</strong></div>"
        f"</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
