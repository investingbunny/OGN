# -*- coding: utf-8 -*-
"""
Modernized NSE Market Data Downloader
Created on Feb 21, 2026
Author: Hariram (Modernized from original OGN v2.0)

This script downloads Equity (CM), Derivatives (FO), and Indices data from the NSE website.
It supports both legacy archive formats and the new UDiFF format (from January 2024).
It also refreshes macro and market-regime pillar sources (FRED, Yahoo Finance, FBIL, BIS,
CCIL, NSE IX, DalalOS FII/DII flows, and NSE's holiday and participant open-interest reports);
a macro series is downloaded only while it may hold new data (`--force` downloads all).
Data is stored in Parquet format for optimal space and performance.
"""

import os
import io
import re
import json
import argparse
import sys
import time
import random
import shutil
import zipfile
import datetime
import threading
import requests
import requests.exceptions
import urllib.parse
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import japan_macro
import nifty_macro
import schiller_macro
from bs4 import BeautifulSoup
from pathlib import Path
from typing import Optional, List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Constants & Configuration ---
BASE_URL = "https://www.nseindia.com"
ALL_REPORTS_URL = f"{BASE_URL}/all-reports"
ARCHIVE_URL = "https://nsearchives.nseindia.com"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "sec-ch-ua": '"Chromium";v="120", "Google Chrome";v="120", "Not=A?Brand";v="99"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "Upgrade-Insecure-Requests": "1",
}

# Rotate User-Agent to avoid detection as a bot
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
]

UDIFF_START_DATE = datetime.date(2024, 1, 1)  # NSE publishes both layouts 1 Jan-5 Jul 2024; UDiFF adds underlying price and lot size
LEGACY_LAST_DATE = datetime.date(2024, 7, 5)  # Last legacy F&O bhavcopy; an F&O day can exist in both layouts only up to here
# UDiFF F&O instrument codes; the legacy layout used FUT*/OPT* codes for the same contracts.
UDIFF_FO_INSTRUMENTS = ('IDF', 'IDO', 'STF', 'STO')
DEFAULT_START_DATE = datetime.date(2010, 1, 1)

# Fixed data folder, independent of the scripts' folder and the working directory (must match OGN.py).
DATA_ROOT = Path(r"C:\OGN-OneDrive\OneDrive\Github projects\OGN") / "MarketData_Parquet"
EQUITY_RAW = DATA_ROOT / "Equity" / "Raw"
EQUITY_PROCESSED = DATA_ROOT / "Equity" / "Processed"
DERIVATIVES_RAW = DATA_ROOT / "Derivatives" / "Raw"
DERIVATIVES_PROCESSED = DATA_ROOT / "Derivatives" / "Processed"
INDICES_RAW = DATA_ROOT / "Indices" / "Raw"
INDICES_PROCESSED = DATA_ROOT / "Indices" / "Processed"
SHORTSELLING_RAW = DATA_ROOT / "ShortSelling" / "Raw"
SHORTSELLING_PROCESSED = DATA_ROOT / "ShortSelling" / "Processed"
VOLATILITY_RAW = DATA_ROOT / "Volatility" / "Raw"
VOLATILITY_PROCESSED = DATA_ROOT / "Volatility" / "Processed"
MARKETACTIVITY_RAW = DATA_ROOT / "MarketActivity" / "Raw"
MARKETACTIVITY_PROCESSED = DATA_ROOT / "MarketActivity" / "Processed"
PRICEBAND_RAW = DATA_ROOT / "PriceBand" / "Raw"
PRICEBAND_PROCESSED = DATA_ROOT / "PriceBand" / "Processed"
PERATIO_RAW = DATA_ROOT / "PERatio" / "Raw"
PERATIO_PROCESSED = DATA_ROOT / "PERatio" / "Processed"
CORPBONDS_RAW = DATA_ROOT / "CorporateBonds" / "Raw"
CORPBONDS_PROCESSED = DATA_ROOT / "CorporateBonds" / "Processed"
DELIVERY_RAW = DATA_ROOT / "DeliveryPositions" / "Raw"
DELIVERY_PROCESSED = DATA_ROOT / "DeliveryPositions" / "Processed"
WDM_RAW = DATA_ROOT / "WDM" / "Raw"
WDM_PROCESSED = DATA_ROOT / "WDM" / "Processed"
PARTICIPANTOI_RAW = DATA_ROOT / "ParticipantOI" / "Raw"
PARTICIPANTOI_PROCESSED = DATA_ROOT / "ParticipantOI" / "Processed"
GIFTNIFTY_RAW = DATA_ROOT / "GiftNifty" / "Raw"
GIFTNIFTY_PROCESSED = DATA_ROOT / "GiftNifty" / "Processed"
# Timestamped quotes stay outside Processed: parquet_cleanup keys every Processed
# file by date, which would keep only one quote per day.
GIFTNIFTY_LIVE = DATA_ROOT / "GiftNifty" / "Live"
CALENDAR_PROCESSED = DATA_ROOT / "Calendar" / "Processed"
MACRO_PROCESSED = DATA_ROOT / "Macro" / "Processed"
# One-time data-store repairs already applied (see _migrate_data_store).
MIGRATIONS_FILE = DATA_ROOT / ".migrations.json"

# Shared schema for every file in Macro/Processed.
MACRO_COLUMNS = [
    'Date', 'Symbol', 'Value', 'Series', 'Name', 'Unit', 'Source',
    'Frequency', 'Description',
]
MACRO_STRING_COLUMNS = (
    'Symbol', 'Series', 'Name', 'Unit', 'Source', 'Frequency', 'Description',
)
MACRO_MAX_HISTORY_YEARS = 50   # First-run lookback when no stored history exists
MACRO_REFRESH_OVERLAP_DAYS = 10
FRED_REVISION_OVERLAP_DAYS = 400
# World Bank restates annual series for several years after first publication.
WORLDBANK_REVISION_OVERLAP_DAYS = 1825

# Freshness: a macro series is downloaded only while it may be stale (see _macro_is_fresh).
# This file in Macro/Processed keeps when each series' source last answered; --force ignores it.
MACRO_CHECKS_FILE = ".last_checked.json"
# Shortest wait between checks of a series whose next observation is due but not yet published.
MACRO_RECHECK_HOURS = {'Daily': 6, 'Weekly': 24, 'Monthly': 24, 'Quarterly': 72, 'Annual': 168}
# Every series is checked at least this often, which picks up revisions of stored observations.
MACRO_REVISION_RECHECK_DAYS = 7
# From this many periods (and 30 days) past its due date, a series, such as a discontinued
# one, is checked only for revisions.
MACRO_OVERDUE_PERIODS = 3
# A daily value fetched before 6 AM IST the next day may come from a session still trading
# (US cash and CME futures close between 1:30 and 3:30 AM IST), so it is fetched again.
MACRO_SETTLE_HOURS = 30
MACRO_PERIODS = {'Weekly': pd.DateOffset(weeks=1), 'Monthly': pd.DateOffset(months=1),
                 'Quarterly': pd.DateOffset(months=3), 'Annual': pd.DateOffset(years=1)}

# Comment out any line below to skip that FRED series.
# Format: (stored symbol, FRED series ID, display name, unit)
FRED_SERIES = [
    ("US02Y", "DGS2", "US Treasury 2-Year Constant Maturity Yield", "Percent"),
    ("US10Y", "DGS10", "US Treasury 10-Year Constant Maturity Yield", "Percent"),
    ("US03M", "DTB3", "US 3-Month Treasury Bill Secondary Market Rate", "Percent"),
    ("GVZ", "GVZCLS", "CBOE Gold ETF Volatility Index", "Index"),
    ("USCORPOAS", "BAMLC0A0CM", "ICE BofA US Corporate Index Option-Adjusted Spread", "Percent"),
    ("USDJPY", "DEXJPUS", "Japanese Yen to US Dollar Spot Exchange Rate", "JPY per USD"),
    ("USDINR", "DEXINUS", "Indian Rupee to US Dollar Spot Exchange Rate", "INR per USD"),
    ("FEDTARU", "DFEDTARU", "Federal Funds Target Range - Upper Limit", "Percent"),
    ("T10Y2Y", "T10Y2Y", "10-Year Minus 2-Year Treasury Constant Maturity Spread", "Percent"),
    ("T10YIE", "T10YIE", "10-Year Breakeven Inflation Rate", "Percent"),
    ("FEDASSETS", "WALCL", "Federal Reserve Total Assets", "Millions of USD"),
    ("USHYOAS", "BAMLH0A0HYM2", "ICE BofA US High Yield Index Option-Adjusted Spread", "Percent"),
    ("WTI", "DCOILWTICO", "Crude Oil Prices: West Texas Intermediate", "USD per Barrel"),
    ("EURUSD", "DEXUSEU", "US Dollar to Euro Spot Exchange Rate", "USD per EUR"),
    ("STLFSI", "STLFSI4", "St. Louis Fed Financial Stress Index", "Index"),
    ("USGDP", "GDPC1", "Real Gross Domestic Product (Quarterly)", "Billions of Chained 2017 USD"),
    ("PAYEMS", "PAYEMS", "Total Nonfarm Payrolls (Monthly)", "Thousands of Persons"),
    ("UNRATE", "UNRATE", "Unemployment Rate (Monthly)", "Percent"),
    ("USCPI", "CPIAUCSL", "Consumer Price Index for All Urban Consumers: All Items (Monthly)", "Index 1982-1984=100"),
    ("USPCE", "PCEPI", "Personal Consumption Expenditures Price Index (Monthly)", "Index 2017=100"),
    ("FEDFUNDS", "FEDFUNDS", "Effective Federal Funds Rate (Monthly)", "Percent"),
    ("US10YM", "GS10", "10-Year Treasury Constant Maturity Rate (Monthly Average)", "Percent"),
    ("HOUST", "HOUST", "Housing Starts: New Privately Owned Housing Units Started (Monthly)", "Thousands of Units"),
    ("INDPRO", "INDPRO", "Industrial Production Index (Monthly)", "Index 2017=100"),
    ("USRETAIL", "RSXFS", "Advance Retail Sales: Retail and Food Services (Monthly)", "Millions of USD"),
    # India. Only series that still return data are listed; NSE/RBI/MoSPI
    # publish no machine-readable feed this pipeline can consume directly.
    ("INTRADEBAL", "XTNTVA01INM667S", "India Merchandise Trade Balance (Monthly)", "USD"),
    ("INCPI", "INDCPIALLMINMEI", "India Consumer Price Index: All Items (Monthly)", "Index 2015=100"),
    ("INPOLRATE", "INTDSRINM193N", "India Central Bank Policy/Discount Rate (Monthly)", "Percent"),
    # --- Market-regime pillars (README "Market-Regime Pillars") ---
    # Pillar 2, currency & domestic liquidity: USDINR is above; the daily 10-year yield
    # is CCIL's (IN10Y), this monthly OECD series is its backfill.
    ("IN10YM", "INDIRLTLT01STM", "India 10-Year Government Bond Yield (Monthly)", "Percent"),
    # Pillar 4, commodities: WTI is above.
    ("BRENT", "DCOILBRENTEU", "Crude Oil Prices: Brent - Europe", "USD per Barrel"),
    ("COPPER", "PCOPPUSDM", "Global Price of Copper (Monthly)", "USD per Metric Ton"),
    # Pillar 5, global rates & credit stress: US02Y, US10Y, T10Y2Y and USHYOAS above.
]

FRED_SERIES_METADATA = {
    "GDPC1": (
        "Quarterly",
        "The ultimate headline measure of overall economic output adjusted for inflation. "
        "It aggregates total consumer spending, business investment, government spending, "
        "and net exports.",
    ),
    "PAYEMS": (
        "Monthly",
        "A cornerstone employment metric tracking the total number of paid U.S. workers "
        "excluding farm workers and private household employees. It serves as a real-time "
        "health check for business hiring momentum.",
    ),
    "UNRATE": (
        "Monthly",
        "Measures the percentage of the labor force that is jobless and actively seeking "
        "employment. It is a primary lagging indicator watched closely by central banks "
        "for labor market slack.",
    ),
    "CPIAUCSL": (
        "Monthly",
        "The most widely cited gauge of headline consumer inflation, measuring average "
        "price changes across a standard basket of consumer goods and services.",
    ),
    "PCEPI": (
        "Monthly",
        "The Federal Reserve's preferred measure of inflation. It accounts for consumer "
        "substitution across products better than the CPI, making it critical for monetary "
        "policy tracking.",
    ),
    "FEDFUNDS": (
        "Monthly",
        "The foundational benchmark interest rate set by the Federal Reserve, which heavily "
        "dictates broader borrowing costs across the entire financial system.",
    ),
    "GS10": (
        "Monthly",
        "The benchmark for long-term debt, driving mortgage rates, corporate bonds, and "
        "long-term financial forecasting. Its relationship with short-term rates forms "
        "the yield curve.",
    ),
    "HOUST": (
        "Monthly",
        "A powerful leading indicator tracking residential construction activity. Housing "
        "data typically reacts swiftly to shifting interest rates and consumer confidence.",
    ),
    "INDPRO": (
        "Monthly",
        "Measures real output across the manufacturing, mining, electric, and gas utilities "
        "sectors. It provides a direct lens into the physical production side of the economy, "
        "independent of services.",
    ),
    "RSXFS": (
        "Monthly",
        "Captures shifts in consumer spending across retail and food services.",
    ),
    "XTNTVA01INM667S": (
        "Monthly",
        "Measures the gap between India's merchandise exports and imports, tracking "
        "vulnerability to global commodity shocks and capital flows.",
    ),
    "INDCPIALLMINMEI": (
        "Monthly",
        "The headline retail inflation metric tracking price changes across a standard "
        "consumer basket; the core anchor for Reserve Bank of India monetary policy. "
        "The OECD stopped updating this series after March 2025.",
    ),
    "INTDSRINM193N": (
        "Monthly",
        "The benchmark rate at which the central bank lends short-term funds to commercial "
        "banks, steering liquidity, credit conditions and systemic borrowing costs. "
        "The IMF stopped updating this series after July 2022.",
    ),
    "INDIRLTLT01STM": (
        "Monthly",
        "OECD monthly average yield on India's 10-year central government bonds, from "
        "December 2011. The daily CCIL benchmark yield is stored as IN10Y.",
    ),
    "PCOPPUSDM": (
        "Monthly",
        "IMF global copper price, monthly average; a proxy for industrial demand and the "
        "global growth cycle. Daily COMEX copper futures are stored as COPPERFUT.",
    ),
}

# Comment out any line below to skip that World Bank series.
# Format: (stored symbol, indicator code, ISO3 country, display name, unit)
WORLDBANK_SERIES = [
    ("INGDPGR", "NY.GDP.MKTP.KD.ZG", "IND", "India Real GDP Growth Rate (Annual)", "Percent"),
    ("INUNRATE", "SL.UEM.TOTL.ZS", "IND", "India Unemployment Rate (Annual)", "Percent"),
]

WORLDBANK_SERIES_METADATA = {
    "NY.GDP.MKTP.KD.ZG": (
        "Annual",
        "The primary headline measure of India's overall economic output adjusted for "
        "inflation, aggregating performance across agriculture, industry and services. "
        "MoSPI publishes this quarterly but offers no machine-readable feed, so the "
        "World Bank annual series is used.",
    ),
    "SL.UEM.TOTL.ZS": (
        "Annual",
        "Share of the labour force that is jobless and actively seeking work, on the ILO "
        "modelled estimate. Stands in for the MoSPI Periodic Labour Force Survey, which "
        "has no machine-readable feed.",
    ),
}

# Comment out any line below to skip that Yahoo Finance series.
# Format: (stored symbol, Yahoo ticker, display name, unit)
YAHOO_SERIES = [
    ("GLD", "GLD", "SPDR Gold Shares ETF", "USD"),
    ("SLV", "SLV", "iShares Silver Trust ETF", "USD"),
    # --- Market-regime pillars (README "Market-Regime Pillars") ---
    # Pillar 2: Currency & domestic liquidity
    ("USDINRSPOT", "INR=X", "USD/INR Spot Exchange Rate", "INR per USD"),
    ("DXY", "DX-Y.NYB", "ICE US Dollar Index", "Index (March 1973=100)"),
    # Pillar 3: Global equity & overnight spillover
    ("SPX", "^GSPC", "S&P 500 Index", "Index points"),
    ("NASDAQ", "^IXIC", "Nasdaq Composite Index", "Index points"),
    ("NDX", "^NDX", "Nasdaq-100 Index", "Index points"),
    ("RUT", "^RUT", "Russell 2000 Index", "Index points"),
    ("ESFUT", "ES=F", "E-mini S&P 500 Futures (Front Month)", "Index points"),
    ("NQFUT", "NQ=F", "E-mini Nasdaq-100 Futures (Front Month)", "Index points"),
    ("NIKKEI", "^N225", "Nikkei 225 Index", "Index points"),
    ("HANGSENG", "^HSI", "Hang Seng Index", "Index points"),
    ("KOSPI", "^KS11", "KOSPI Composite Index", "Index points"),
    ("INDIAVIX", "^INDIAVIX", "India VIX", "Index"),
    ("VIX", "^VIX", "CBOE Volatility Index", "Index"),
    # Pillar 4: Commodities
    ("BRENTFUT", "BZ=F", "Brent Crude Oil Futures (Front Month)", "USD per Barrel"),
    ("WTIFUT", "CL=F", "WTI Crude Oil Futures (Front Month)", "USD per Barrel"),
    ("GOLDFUT", "GC=F", "COMEX Gold Futures (Front Month)", "USD per Troy Ounce"),
    ("COPPERFUT", "HG=F", "COMEX Copper Futures (Front Month)", "USD per Pound"),
    # Pillar 6: Sector ratio input; the NSE index files do not keep NIFTY IT.
    ("NIFTYIT", "^CNXIT", "NIFTY IT Index", "Index points"),
]

YAHOO_SERIES_DESCRIPTIONS = {
    "INR=X": "Daily USD/INR spot close. Timelier than USDINR, FRED's weekly-updated "
             "New York noon rate; the official FBIL reference rate is USDINRREF.",
    "DX-Y.NYB": "The dollar against six major currencies. A stronger dollar tends to "
                "coincide with foreign portfolio outflows from emerging markets.",
    "^GSPC": "S&P 500 close; the main overnight cue for Indian equities.",
    "^IXIC": "Nasdaq Composite close; technology-heavy US benchmark.",
    "^NDX": "Nasdaq-100 close: the largest non-financial Nasdaq stocks.",
    "^RUT": "Russell 2000 close: US small caps, a gauge of risk appetite.",
    "ES=F": "Continuous front-month CME E-mini S&P 500 futures. Trades nearly round the "
            "clock, so it moves after the cash close; contract rolls can cause small jumps.",
    "NQ=F": "Continuous front-month CME E-mini Nasdaq-100 futures. Trades nearly round "
            "the clock; contract rolls can cause small jumps.",
    "^N225": "Nikkei 225 close; Asian session peer that trades before and during NSE hours.",
    "^HSI": "Hang Seng Index close; Asian session peer and China-risk gauge.",
    "^KS11": "KOSPI Composite close; Asian session peer, sensitive to global tech demand.",
    "^INDIAVIX": "NSE's expected 30-day NIFTY volatility, derived from NIFTY option prices.",
    "^VIX": "CBOE expected 30-day S&P 500 volatility, derived from S&P 500 option prices; "
            "a global risk-off gauge.",
    "BZ=F": "Continuous front-month ICE Brent crude futures; BRENT is FRED's Europe spot "
            "price. India imports most of its crude, so oil weighs on the rupee.",
    "CL=F": "Continuous front-month NYMEX WTI crude futures; WTI is FRED's Cushing spot price.",
    "GC=F": "Continuous front-month COMEX gold futures; a safe-haven gauge.",
    "HG=F": "Continuous front-month COMEX copper futures; COPPER is the IMF monthly average.",
    "^CNXIT": "NIFTY IT index close. Input to the NIFTYIT_NIFTY sector ratio; NSE's own "
              "index files here keep only the five broad indices.",
}

# Ratios derived from series already stored in Macro/Processed.
# Format: (stored symbol, numerator symbol, denominator symbol, display name)
MACRO_RATIOS = [
    ("GLD_SLV", "GLD", "SLV", "SPDR Gold Shares / iShares Silver Trust Price Ratio"),
]

# Pillar 6: sector ratios, computed after the NSE downloads. An input missing from
# Macro/Processed is read from the Close column of Indices/Processed.
# Format: (stored symbol, numerator symbol, denominator symbol, display name)
SECTOR_RATIOS = [
    ("BANKNIFTY_NIFTY", "BANKNIFTY", "NIFTY", "NIFTY Bank / NIFTY 50 Close Ratio"),
    ("NIFTYIT_NIFTY", "NIFTYIT", "NIFTY", "NIFTY IT / NIFTY 50 Close Ratio"),
]

# Pillar 2: FBIL (Financial Benchmarks India) benchmarks, read from the public JSON API
# behind fbil.org.in. Comment out any line below to skip that benchmark.
# Format: (stored symbol, FBIL product, row field to match or None, value, display name, unit)
FBIL_API_URL = "https://www.fbil.org.in/wasdm"
FBIL_HISTORY_START = datetime.date(2015, 1, 1)  # The API's earliest data, overnight MIBOR, starts 22 July 2015
FBIL_SERIES = [
    ("USDINRREF", "refrates", "subProdName", "INR / 1 USD", "FBIL USD/INR Reference Rate", "INR per USD"),
    ("INMIBOR", "ovnmibor", None, None, "FBIL Overnight MIBOR", "Percent"),
    ("INTBILL3M", "tbill", "tenorName", "3 Months", "FBIL 3-Month Treasury Bill Benchmark Yield", "Percent"),
    ("INTBILL6M", "tbill", "tenorName", "6 Months", "FBIL 6-Month Treasury Bill Benchmark Yield", "Percent"),
    ("INTBILL12M", "tbill", "tenorName", "12 Months", "FBIL 12-Month Treasury Bill Benchmark Yield", "Percent"),
]
FBIL_SERIES_DESCRIPTIONS = {
    "USDINRREF": "Official USD/INR reference rate published by FBIL on Indian business days, "
                 "from July 2018.",
    "INMIBOR": "FBIL Overnight MIBOR, the interbank call-money benchmark, from July 2015. "
               "Before weekends and holidays the overnight tenor spans several days.",
    "INTBILL3M": "FBIL benchmark yield for 3-month (91-day) Treasury Bills, from August 2017.",
    "INTBILL6M": "FBIL benchmark yield for 6-month (182-day) Treasury Bills, from August 2017.",
    "INTBILL12M": "FBIL benchmark yield for 12-month (364-day) Treasury Bills, from August 2017.",
}

# Pillar 2: RBI policy repo rate from the BIS central bank policy rate database
# (parsed by japan_macro.parse_bis_csv). BIS publishes weeks late, so each run also stores
# the rate RBI's home page lists under 'rbi_label' for the run date (Source RBI) until BIS
# covers that day.
RBI_HOME_URL = "https://www.rbi.org.in/"
BIS_SERIES = [
    {
        'symbol': 'INREPO', 'series': 'WS_CBPOL/D.IN', 'name': 'RBI Policy Repo Rate',
        'unit': 'Percent', 'frequency': 'Daily', 'rbi_label': 'Policy Repo Rate',
        'dimensions': {'FREQ': 'D', 'REF_AREA': 'IN'}, 'unit_code': '368', 'unit_mult': 0,
        'description': "RBI policy repo rate as published daily by BIS. Changes on RBI "
                       "policy decision dates; BIS updates with a lag of several weeks.",
    },
]

# Pillar 1: FII/FPI and DII cash-market activity (Rs crore) from the DalalOS REST API, which
# keeps NSE's provisional daily release from 4 April 2006 (DII from 16 April 2007). It needs a
# free key in the DALALOS_API_KEY environment variable; every call costs one DalalOS credit.
DALALOS_FIIDII_URL = "https://mcp.dalalos.in/v1/market-fii-dii-flow"
DALALOS_KEY_ENV = "DALALOS_API_KEY"
DALALOS_KEYS_PAGE = "https://dalalos.in/dashboard/keys"
FIIDII_HISTORY_START = datetime.date(2006, 4, 4)  # DalalOS's first day
FIIDII_DII_START = datetime.date(2007, 4, 16)  # DalalOS's first DII day; DII is blank before it
# A file starting this close to its first day above counts as complete. Every call costs a credit,
# even one that finds no rows, so first days DalalOS cannot give are not asked for every run.
FIIDII_START_SLACK = datetime.timedelta(days=7)
FIIDII_WINDOW_DAYS = 366  # Most days one call may span, both ends included
# DalalOS adds each trading day at about 8:20 PM IST; before this, the day before is the newest.
FIIDII_RELEASE_TIME = datetime.time(21, 0)
# After a call that found no figures for the newest trading day (DalalOS posting late, or a closure
# missing from the holiday list), the next call waits this long, so reruns cost no credits.
FIIDII_RETRY_HOURS = 2
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
# Write order: the FII files mark what is stored, so they are written last (see _fii_dii_windows).
FIIDII_SYMBOLS = ('DIIBUY', 'DIISELL', 'DIINET', 'FIIBUY', 'FIISELL', 'FIINET')
FIIDII_UPSTREAMS = {'nse': 'NSE', 'moneycontrol': 'Moneycontrol'}
FIIDII_DESCRIPTION = ("Provisional cash-market buy, sell and net of FII/FPIs and DIIs as NSE "
                      "publishes it after the close, from the DalalOS API. Source names each "
                      "day's origin: NSE, or Moneycontrol for older days.")

# Latest-day sources: each run stores what the source shows now, so history starts
# with the first run and a day missed by every run stays missing.
# Pillar 2: CCIL tenor-wise indicative yields; IN10Y keeps the 9Y-10Y central G-Sec.
CCIL_YIELDS_URL = "https://www.ccilindia.com/tenorwise-indicative-yields"
CCIL_10Y_BUCKET = "9Y-10Y"
# Pillar 3: GIFT Nifty quote from NSE's market-status feed (the NSE home-page ticker).
NSE_MARKET_STATUS_URL = f"{BASE_URL}/api/marketStatus"
GIFTNIFTY_QUOTES_FILE = "GIFTNIFTY_QUOTES.parquet"

# Pillar 3: GIFT Nifty daily history from the NSE IX futures bhavcopy (GIFT Nifty is NSE
# IX's NIFTY 50 future). G_T1 is the full trading day, whose close and settlement come at
# 2:45 AM IST the next morning; G_T covers session 1 only (6:30 AM-3:40 PM IST).
NSEIX_REPORT_URL = "https://www.nseix.com/api/content/daily_report"
NSEIX_REPORTS_PAGE = "https://www.nseix.com/markets/reports"
GIFTNIFTY_START_DATE = datetime.date(2023, 7, 3)  # First GIFT Nifty session on NSE IX
# A missing full-day file is awaited this many days, then the session-1 rows are kept.
GIFTNIFTY_PUBLISH_GRACE_DAYS = 4
GIFTNIFTY_CONTRACT = re.compile(r'^FUTIDXNIFTY(?P<expiry>\d{2}-[A-Z]{3}-\d{4})$')

# Pillar 1: NSE F&O participant-wise open interest (contracts by Client, DII, FII and Pro).
PARTICIPANT_OI_START_DATE = datetime.date(2012, 1, 1)  # NSE archives start on 2 January 2012
PARTICIPANT_NAMES = {'CLIENT': 'Client', 'DII': 'DII', 'FII': 'FII', 'PRO': 'Pro', 'TOTAL': 'TOTAL'}

# Earliest day each per-day category is requested; others start at DEFAULT_START_DATE.
CATEGORY_START_DATES = {'poi': PARTICIPANT_OI_START_DATE, 'gift': GIFTNIFTY_START_DATE}

# Pillar 6: NSE trading holidays (current year only; NSE's API has no history).
NSE_HOLIDAYS_URL = f"{BASE_URL}/api/holiday-master?type=trading"
NSE_HOLIDAYS_PAGE = f"{BASE_URL}/resources/exchange-communication-holidays"
NSE_HOLIDAYS_FILE = "NSE_HOLIDAYS.parquet"
# Pillar 6: FOMC, US CPI and RBI policy dates, kept by hand in the CSV beside this script.
MACRO_EVENTS_CSV = Path(__file__).resolve().with_name("macro_event_calendar.csv")
MACRO_EVENTS_FILE = "MACRO_EVENTS.parquet"
MACRO_EVENT_TYPES = ('FOMC', 'US_CPI', 'RBI_MPC', 'RBI_POLICY')
# Event types with a published forward schedule, and how far ahead it should reach.
SCHEDULED_EVENT_TYPES = ('FOMC', 'US_CPI', 'RBI_MPC')
MACRO_EVENTS_MIN_LEAD_DAYS = 60

# Pillar 6: market breadth from the stored Equity bhavcopy days. Only these series are
# counted (EQ also holds ETFs); changing them needs NSEADV/NSEDEC/NSEUNCH/NSEADR deleted.
BREADTH_SERIES = ('EQ',)
BREADTH_SYMBOLS = ('NSEADV', 'NSEDEC', 'NSEUNCH', 'NSEADR')

# Budget day (Feb 1) is always attempted even if it falls on a weekend.
# Actual market holidays (Republic Day, Holi, etc.) vary each year and are
# handled dynamically: a genuine 404 creates a .nodata marker so the day
# is never retried.  Weekend dates (Feb 1 on Sat/Sun) get a .nodata_weekend
# marker without making any HTTP request.  Transient failures (403, timeouts,
# etc.) do NOT create markers so they are retried on the next run.
BUDGET_DAY = (2, 1)  # (month, day) — always try this date

# Hold datetime.date objects, so pandas reports them as dtype `object`.
# They must never be swept up by the mixed-type coercion loops: stringifying
# them makes the column uncomparable against dates in the stored file.
DATE_COLUMNS = ('Date', 'Expiry')

# Raw prefixes of reports whose rows have no identifying columns (Market
# Activity summary lines, short-sale records, WDM trades): two rows there are
# duplicates only when every column matches.
KEYLESS_PREFIXES = ('ma', 'ss', 'wdm')

# A raw day is saved as {prefix}_YYYYMMDD.parquet; text after the date marks
# another copy of that day, such as a OneDrive sync conflict "cm_20240315 (1)".
RAW_DAY_FILE = re.compile(r'^[a-z]+_(?P<day>\d{8})(?P<copy>.*)\.parquet$')

# NSE heads the Market Activity report with its date (",19-Oct-2026"), which
# named a column after every day; that column is stored as 'Details'.
MARKET_ACTIVITY_DATE_HEADER = re.compile(r'^\d{1,2}-[A-Za-z]{3}-\d{4}$')

# WDM issue lists open with a title line (",,,Issues added on 19 October 2026"),
# which earlier versions read as the header. The real header, the same since
# 2011, then sat in the first data row; the title took the 4th column's place.
WDM_TITLE = re.compile(r'^\s*issues\s+(added|matured)\s+on\b', re.IGNORECASE)
WDM_ISSUE_HEADERS = {
    'added': ['ST', 'Security', 'Issue', 'Issue Description', 'Coupon', 'Issue Date',
              'Maturity Date', 'Next IP Date', 'Coupon Freq', 'Rating', 'Listed'],
    'matured': ['ST', 'Security', 'Issue', 'Issue Description', 'Coupon', 'Issue Date',
                'Maturity Date', 'Rating', 'Listed'],
}
WDM_ISSUE_SYMBOLS = {'added': 'Debt_add', 'matured': 'Debt_mat'}

# Cell text the merge's text conversion produces for a missing value.
BLANK_TEXT = ('', 'nan', 'None', '<NA>', 'NaT')
# Attempts to replace a processed file another program (OneDrive, a virus
# scanner) briefly holds open.
REPLACE_ATTEMPTS = 5


class HTTP403Error(Exception):
    """Raised when the server returns 403 Forbidden (data not available)."""
    pass


class DownloadFailedError(Exception):
    """Raised when download fails due to transient/non-404 errors.

    Unlike HTTP403Error (access denied) or a None return (genuine 404),
    this indicates the download could not be completed but the data may
    still exist.  Days that fail with this error should NOT be marked
    with .nodata so they can be retried on the next run.
    """
    pass


class NSEMarketDataDownloader:
    """Class to handle robust downloading and storage of NSE market data."""

    MAX_WORKERS = 4  # Concurrent download threads
    REQUEST_DELAY = 0.15  # Minimum seconds between requests (per-thread)
    BATCH_COOLDOWN = 0.5  # Seconds to pause between download batches
    SESSION_REFRESH_AFTER = 150  # Re-init session after this many requests
    force_refresh = False  # --force: download every macro series, fresh or not

    def __init__(self, initialize_nse: bool = True):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._session_lock = threading.Lock()
        self._throttle_lock = threading.Lock()
        self._last_request_time = 0.0
        self._request_count = 0
        self._last_session_init = 0.0
        self._consecutive_failures = 0
        # First, so a missing data folder stops the run before NSE is contacted.
        self._create_dirs()
        if initialize_nse:
            self._init_session()

    def _init_session(self):
        """Initializes the session with NSE cookies (thread-safe)."""
        with self._session_lock:
            # Avoid re-initializing too frequently (min 10s gap)
            now = time.time()
            if now - self._last_session_init < 10:
                return
            try:
                self.session.cookies.clear()
                # Visit main page first to get initial cookies (like a real browser)
                init_headers = {
                    "sec-fetch-dest": "document",
                    "sec-fetch-mode": "navigate",
                    "sec-fetch-site": "none",
                    "sec-fetch-user": "?1",
                }
                self.session.get(BASE_URL, timeout=15, headers=init_headers)
                time.sleep(1)  # Small delay like a real user
                init_headers["sec-fetch-site"] = "same-origin"
                self.session.get(ALL_REPORTS_URL, timeout=15, headers=init_headers)
                self._last_session_init = now
                self._consecutive_failures = 0
                print("Session (re)initialized successfully.")
            except Exception as e:
                print(f"Warning: Failed to initialize session: {e}")

    def _create_dirs(self):
        """Ensures all category directories exist inside the existing data folder.

        The data folder itself is never created: when it is missing, the store has
        usually not been moved or synced yet, and a new one would download all
        history again.
        """
        if not DATA_ROOT.is_dir():
            raise FileNotFoundError(
                f"Data folder not found: {DATA_ROOT}\n"
                "Stopped before downloading or creating anything. Move the existing "
                "MarketData_Parquet folder there and let OneDrive finish syncing, then run again.\n"
                "To start a new data store instead, create that empty folder first.")
        for path in [EQUITY_RAW, EQUITY_PROCESSED, DERIVATIVES_RAW, DERIVATIVES_PROCESSED,
                     INDICES_RAW, INDICES_PROCESSED, SHORTSELLING_RAW, SHORTSELLING_PROCESSED,
                     VOLATILITY_RAW, VOLATILITY_PROCESSED, MARKETACTIVITY_RAW, MARKETACTIVITY_PROCESSED,
                     PRICEBAND_RAW, PRICEBAND_PROCESSED, PERATIO_RAW, PERATIO_PROCESSED,
                     CORPBONDS_RAW, CORPBONDS_PROCESSED, DELIVERY_RAW, DELIVERY_PROCESSED,
                     WDM_RAW, WDM_PROCESSED, PARTICIPANTOI_RAW, PARTICIPANTOI_PROCESSED,
                     GIFTNIFTY_RAW, GIFTNIFTY_PROCESSED, GIFTNIFTY_LIVE, CALENDAR_PROCESSED,
                     MACRO_PROCESSED]:
            path.mkdir(parents=True, exist_ok=True)

    def get_trading_days(self, start_date: datetime.date, end_date: datetime.date) -> List[datetime.date]:
        """Returns all calendar days in the range.

        Weekend days are included so that _concurrent_download can create
        .nodata_weekend markers for them (skipping HTTP requests).
        Actual market holidays are handled via .nodata markers — a genuine
        404 response creates a marker so the day is never retried.
        """
        all_days = pd.date_range(start=start_date, end=end_date, freq='D')
        return [d.date() for d in all_days]

    def _download_file(self, url: str, referer: Optional[str] = None) -> Optional[bytes]:
        """Downloads a file with comprehensive error handling, retry logic, and backoff.

        Handles:
        - HTTP 403/429: Rate limiting — backs off and re-initializes session
        - HTTP 5xx: Server errors — retries with exponential backoff
        - HTTP 404: Not found — returns None immediately (no retry)
        - ConnectionError: Network issues, resets — retries with backoff
        - Timeout: Slow server — retries with increasing timeout
        - SSLError: Certificate issues — retries once then raises DownloadFailedError
        - ChunkedEncodingError: Incomplete response — retries
        - HTML error pages disguised as 200 — detected and treated as failure

        Returns:
            bytes on success, None on HTTP 404 (genuine not-found).

        Raises:
            HTTP403Error: On HTTP 403 (access denied, never retried).
            DownloadFailedError: On all other failures after retries exhausted
                (transient errors, HTML block pages, SSL errors, etc.).
        """
        # Throttle: ensure minimum gap between requests across all threads
        with self._throttle_lock:
            now = time.time()
            elapsed = now - self._last_request_time
            if elapsed < self.REQUEST_DELAY:
                time.sleep(self.REQUEST_DELAY - elapsed)
            self._last_request_time = time.time()
            self._request_count += 1
            # Proactively refresh session before hitting rate limits
            if self._request_count % self.SESSION_REFRESH_AFTER == 0:
                self._init_session()
                time.sleep(1)
        headers = {}
        if referer:
            headers["Referer"] = referer
        # Rotate User-Agent to reduce chance of bot detection
        headers["User-Agent"] = random.choice(_USER_AGENTS)

        # Modern browser sec-fetch headers — critical for Cloudflare/bot detection
        if ARCHIVE_URL in url:
            # Archive downloads look like cross-site navigations from the reports page
            headers["sec-fetch-dest"] = "document"
            headers["sec-fetch-mode"] = "navigate"
            headers["sec-fetch-site"] = "same-site"
            headers["sec-fetch-user"] = "?1"
        elif "/api/" in url:
            # API calls look like async XHR from the same origin
            headers["sec-fetch-dest"] = "empty"
            headers["sec-fetch-mode"] = "cors"
            headers["sec-fetch-site"] = "same-origin"
        else:
            headers["sec-fetch-dest"] = "document"
            headers["sec-fetch-mode"] = "navigate"
            headers["sec-fetch-site"] = "none"
            headers["sec-fetch-user"] = "?1"

        max_retries = 3
        base_delay = 0.5

        for attempt in range(max_retries):
            delay = base_delay * (2 ** attempt)  # Exponential backoff: 1, 2, 4, 8, 16s
            try:
                r = self.session.get(url, timeout=20 + attempt * 5, headers=headers)

                if r.status_code == 200:
                    # Check if it's actually an HTML error page disguised as 200
                    content_type = r.headers.get('Content-Type', '')
                    if content_type.startswith('text/html') and b'<!DOCTYPE html>' in r.content[:100]:
                        # Likely a login/block page — re-init session and retry
                        if attempt < max_retries - 1:
                            print(f"  HTML error page received for {url.split('?')[0]}... re-initializing session.")
                            self._init_session()
                            time.sleep(delay)
                            continue
                        raise DownloadFailedError(f"HTML error page for {url.split('?')[0]}")
                    self._consecutive_failures = 0
                    return r.content

                elif r.status_code == 404:
                    # Not found — no point retrying
                    return None

                elif r.status_code == 403:
                    # Forbidden — data not available, no retry
                    raise HTTP403Error(f"HTTP 403 for {url.split('?')[0]}")

                elif r.status_code == 401:
                    # Unauthorized — likely session expired
                    print(f"  HTTP 401 for {url.split('?')[0]}... "
                          f"re-initializing session (attempt {attempt+1}/{max_retries}).")
                    self._init_session()
                    time.sleep(delay + 2)

                elif r.status_code == 429:
                    # Rate limited — back off significantly
                    retry_after = int(r.headers.get('Retry-After', delay * 3))
                    print(f"  Rate limited (429). Waiting {retry_after}s before retry "
                          f"(attempt {attempt+1}/{max_retries}).")
                    time.sleep(retry_after)

                elif r.status_code >= 500:
                    # Server error — transient, retry with backoff
                    print(f"  Server error {r.status_code} for {url.split('?')[0]}... "
                          f"retrying in {delay:.0f}s (attempt {attempt+1}/{max_retries}).")
                    time.sleep(delay)

                else:
                    # Other unexpected status codes
                    print(f"  Unexpected HTTP {r.status_code} for {url.split('?')[0]}... "
                          f"retrying in {delay:.0f}s (attempt {attempt+1}/{max_retries}).")
                    time.sleep(delay)

            except requests.exceptions.ConnectionError as e:
                # Connection reset, refused, DNS failure, etc.
                self._consecutive_failures += 1
                print(f"  Connection error (attempt {attempt+1}/{max_retries}): {type(e).__name__}")
                if self._consecutive_failures >= 5:
                    print("  Multiple consecutive connection failures — re-initializing session.")
                    self._init_session()
                time.sleep(delay + 1)

            except requests.exceptions.Timeout as e:
                # Request timed out
                print(f"  Timeout (attempt {attempt+1}/{max_retries}): {e}")
                time.sleep(delay)

            except requests.exceptions.SSLError as e:
                # SSL/TLS certificate issues
                print(f"  SSL error (attempt {attempt+1}/{max_retries}): {e}")
                if attempt >= 1:
                    # SSL errors are usually not transient — don't keep retrying
                    raise DownloadFailedError(f"Persistent SSL error for {url.split('?')[0]}")
                time.sleep(delay)

            except requests.exceptions.ChunkedEncodingError as e:
                # Incomplete response / connection dropped mid-transfer
                print(f"  Incomplete response (attempt {attempt+1}/{max_retries}): {e}")
                time.sleep(delay)

            except requests.exceptions.ContentDecodingError as e:
                # Corrupted gzip/deflate response
                print(f"  Decoding error (attempt {attempt+1}/{max_retries}): {e}")
                time.sleep(delay)

            except requests.exceptions.RequestException as e:
                # Catch-all for any other requests library errors
                print(f"  Request error (attempt {attempt+1}/{max_retries}): {type(e).__name__}: {e}")
                time.sleep(delay)

            except HTTP403Error:
                # 403 must not be retried — propagate immediately
                raise

            except Exception as e:
                # Truly unexpected errors (shouldn't happen, but don't crash)
                print(f"  Unexpected error (attempt {attempt+1}/{max_retries}): {type(e).__name__}: {e}")
                time.sleep(delay)

        raise DownloadFailedError(
            f"All {max_retries} attempts exhausted for {url.split('?')[0]}")

    # --- Generic report parsing helpers ---

    def _read_csv_with_encoding(self, content_bytes: bytes, **kwargs) -> Optional[pd.DataFrame]:
        """Reads CSV content trying multiple encodings."""
        for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
            try:
                return pd.read_csv(io.BytesIO(content_bytes), encoding=encoding,
                                   on_bad_lines='skip', skipinitialspace=True, **kwargs)
            except (UnicodeDecodeError, UnicodeError):
                continue
            except Exception:
                return None
        return None

    def _parse_report_content(self, content: bytes, date: datetime.date,
                               clean_fn, label: str) -> Optional[pd.DataFrame]:
        """Parses downloaded report content (handles both ZIP and plain CSV).

        Returns None if data is genuinely empty (no rows).
        Raises DownloadFailedError if content could not be decoded/parsed.
        """
        try:
            if content[:2] == b'PK':
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    data_files = [n for n in z.namelist()
                                  if n.lower().endswith(('.csv', '.dat', '.txt'))]
                    if not data_files:
                        data_files = z.namelist()
                    if not data_files:
                        return None
                    with z.open(data_files[0]) as f:
                        raw_bytes = f.read()
            else:
                raw_bytes = content

            df = self._read_csv_with_encoding(raw_bytes)
            if df is None:
                raise DownloadFailedError(f"Could not decode {label} CSV for {date}")
            if df.empty:
                return None
            return clean_fn(df, date)
        except zipfile.BadZipFile:
            df = self._read_csv_with_encoding(content)
            if df is None:
                raise DownloadFailedError(f"Could not decode {label} (bad zip fallback) for {date}")
            if df.empty:
                return None
            return clean_fn(df, date)
        except DownloadFailedError:
            raise
        except Exception as e:
            print(f"Error parsing {label} for {date}: {e}")
            raise DownloadFailedError(f"Parse error for {label} {date}: {e}") from e

    def _parse_delivery_content(self, content: bytes, date: datetime.date) -> Optional[pd.DataFrame]:
        """Parses Delivery Positions content (DAT/CSV/ZIP formats).

        Returns None if data is genuinely empty.
        Raises DownloadFailedError if content could not be decoded/parsed.

        MTO DAT files from NSE have a multi-line preamble:
          Line 1: Title ("Security Wise Delivery Position ...")
          Line 2: "10,MTO,..." metadata
          Line 3: "Trade Date <...>,Settlement Type <...>"
          Line 4: Column header ("Record Type,Sr No,Name of Security,...")
          Line 5+: Data rows ("20,1,SYMBOL,...")
        """
        try:
            raw_bytes = content
            if content[:2] == b'PK':
                try:
                    with zipfile.ZipFile(io.BytesIO(content)) as z:
                        data_files = [n for n in z.namelist()
                                      if n.lower().endswith(('.csv', '.dat', '.txt'))]
                        if not data_files:
                            data_files = z.namelist()
                        if not data_files:
                            return None
                        with z.open(data_files[0]) as f:
                            raw_bytes = f.read()
                except zipfile.BadZipFile:
                    pass  # Try raw_bytes as-is

            # Decode to text
            text = None
            for enc in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    text = raw_bytes.decode(enc)
                    break
                except (UnicodeDecodeError, UnicodeError):
                    continue
            if text is None:
                raise DownloadFailedError(f"Could not decode Delivery Positions for {date}")

            lines = text.strip().split('\n')

            # Find the actual header line — look for a line containing
            # "Record Type" or "Name of Security" or "Quantity Traded"
            header_idx = None
            for i, line in enumerate(lines):
                line_lower = line.lower()
                if ('record type' in line_lower and 'name of security' in line_lower) or \
                   ('record type' in line_lower and 'quantity traded' in line_lower):
                    header_idx = i
                    break

            if header_idx is not None:
                # Read data lines only (skip header — it's often missing the Series column)
                data_text = '\n'.join(lines[header_idx + 1:])
                sep = '|' if '|' in lines[header_idx] else ','

                # Count fields in header vs first data line to detect mismatch
                header_fields = len(lines[header_idx].split(sep))
                first_data = lines[header_idx + 1].strip() if header_idx + 1 < len(lines) else ''
                data_fields = len(first_data.split(sep)) if first_data else header_fields

                if data_fields > header_fields:
                    # Header is missing columns (common: Series column missing)
                    # Use known 7-column layout: Record Type, Sr No, Symbol, Series, Qty, Deliv Qty, Pct
                    std_cols = ['Record Type', 'Sr No', 'Symbol', 'Series',
                                'Qty Traded', 'Deliverable Qty', 'Delivery Pct']
                    df = pd.read_csv(io.StringIO(data_text), sep=sep, header=None,
                                     on_bad_lines='skip', skipinitialspace=True)
                    if len(df.columns) <= len(std_cols):
                        df.columns = std_cols[:len(df.columns)]
                    else:
                        df.columns = std_cols + [f'Extra_{i}' for i in range(len(df.columns) - len(std_cols))]
                else:
                    # Header matches data — use it
                    full_text = '\n'.join(lines[header_idx:])
                    df = pd.read_csv(io.StringIO(full_text), sep=sep, on_bad_lines='skip',
                                     skipinitialspace=True)
            else:
                # Fallback: detect delimiter and try reading as-is
                first_line = lines[0] if lines else ''
                sep = '|' if '|' in first_line else ','
                df = pd.read_csv(io.StringIO(text), sep=sep, on_bad_lines='skip',
                                 skipinitialspace=True)

            if df is None:
                raise DownloadFailedError(f"Could not parse Delivery Positions CSV for {date}")
            if df.empty:
                return None

            # If first column name is numeric, it's a headerless DAT file
            first_col_name = str(df.columns[0]).strip()
            if first_col_name.isdigit():
                df = pd.read_csv(io.StringIO(data_text if header_idx is not None else text),
                                 sep=sep, header=None,
                                 on_bad_lines='skip', skipinitialspace=True)
                std_cols = ['Record Type', 'Sr No', 'Symbol', 'Series',
                            'Qty Traded', 'Deliverable Qty', 'Delivery Pct']
                if len(df.columns) <= len(std_cols):
                    df.columns = std_cols[:len(df.columns)]
                else:
                    df.columns = std_cols + [f'Extra_{i}' for i in range(len(df.columns) - len(std_cols))]

            return self._clean_delivery_data(df, date)
        except DownloadFailedError:
            raise
        except Exception as e:
            print(f"Error parsing Delivery Positions for {date}: {e}")
            raise DownloadFailedError(f"Parse error for Delivery Positions {date}: {e}") from e

    MACRO_MAX_RETRIES = 3  # Attempts per macro source before giving up

    def download_fred_series(self, symbol: str, series_id: str, name: str,
                             unit: str, start_date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads one FRED series from `start_date` onwards.

        Tolerates FRED's legacy `DATE` header alongside the current
        `observation_date`, and any casing of the value column. HTTP and
        content/parse failures are retried with exponential backoff.
        """
        url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv"
               f"?id={series_id}&cosd={start_date.isoformat()}")

        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            retry_delay = float(2 ** attempt)
            try:
                response = requests.get(url, timeout=30 + attempt * 15)
                if response.status_code == 404:
                    return None
                if response.status_code == 429:
                    try:
                        retry_delay = max(
                            retry_delay, float(response.headers.get('Retry-After', 0)))
                    except (TypeError, ValueError):
                        pass
                response.raise_for_status()
                content = response.content
                if not content.strip():
                    raise DownloadFailedError(f"Empty FRED response for {series_id}")
                head = content[:200].lstrip().lower()
                if head.startswith(b'<!doctype html') or head.startswith(b'<html'):
                    raise DownloadFailedError(
                        f"FRED returned an HTML page for {series_id}")

                try:
                    df = pd.read_csv(
                        io.BytesIO(content),
                        na_values=['.', 'NA', 'N/A', 'null', 'NaN'],
                    )
                except Exception as e:
                    raise DownloadFailedError(
                        f"Could not parse FRED CSV for {series_id}: {e}") from e

                if df.empty:
                    return None
                if len(df.columns) < 2:
                    raise DownloadFailedError(
                        f"Incomplete FRED CSV for {series_id}: {list(df.columns)}")

                date_col = self._pick_column(
                    df.columns,
                    ('observation_date', 'date', 'time_period', 'datetime', 'timestamp'),
                )
                if date_col is None:
                    date_col = df.columns[0]

                value_col = self._pick_column(
                    df.columns, (series_id.lower(), 'value'))
                if value_col is None:
                    remaining = [c for c in df.columns if c != date_col]
                    if not remaining:
                        raise DownloadFailedError(
                            f"No value column in FRED CSV for {series_id}: "
                            f"{list(df.columns)}")
                    value_col = remaining[0]

                frequency, description = FRED_SERIES_METADATA.get(
                    series_id, ('', ''))
                out = df[[date_col, value_col]].rename(
                    columns={date_col: 'Date', value_col: 'Value'})
                out['Symbol'] = symbol
                out['Series'] = series_id
                out['Name'] = name
                out['Unit'] = unit
                out['Source'] = 'FRED'
                out['Frequency'] = frequency
                out['Description'] = description

                out = self._macro_normalize(out)
                out = out[out['Date'] >= start_date]
                return out if not out.empty else None
            except (requests.exceptions.RequestException, DownloadFailedError) as e:
                last_error = e
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    print(f"  [{symbol}] FRED attempt {attempt + 1}/"
                          f"{self.MACRO_MAX_RETRIES} failed: {e}. "
                          f"Retrying in {retry_delay:.0f}s.", flush=True)
                    time.sleep(retry_delay)

        raise DownloadFailedError(
            f"FRED download failed for {series_id} after "
            f"{self.MACRO_MAX_RETRIES} attempts: {last_error}")

    WORLDBANK_BASE_URL = "https://api.worldbank.org/v2"

    def download_worldbank_series(self, symbol: str, indicator: str, country: str,
                                  name: str, unit: str,
                                  start_date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads one World Bank indicator for `country` from `start_date`.

        The v2 API answers with [paging_metadata, observations]; annual points
        carry a bare year in `date`, which normalises to 1 January of that year.
        """
        end_year = datetime.date.today().year
        url = (f"{self.WORLDBANK_BASE_URL}/country/{country}/indicator/{indicator}"
               f"?format=json&per_page=1000&date={start_date.year}:{end_year}")

        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            retry_delay = float(2 ** attempt)
            try:
                response = requests.get(url, timeout=30 + attempt * 15)
                if response.status_code == 404:
                    return None
                if response.status_code == 429:
                    try:
                        retry_delay = max(
                            retry_delay, float(response.headers.get('Retry-After', 0)))
                    except (TypeError, ValueError):
                        pass
                response.raise_for_status()

                try:
                    payload = response.json()
                except ValueError as e:
                    raise DownloadFailedError(
                        f"World Bank returned non-JSON for {indicator}: {e}") from e

                # The API reports its own errors inside an HTTP 200 body.
                if not isinstance(payload, list) or not payload:
                    raise DownloadFailedError(
                        f"World Bank error for {indicator}: {str(payload)[:160]}")
                if len(payload) < 2 or payload[1] is None:
                    return None

                rows = [(o.get('date'), o.get('value')) for o in payload[1]
                        if isinstance(o, dict) and o.get('value') is not None]
                if not rows:
                    return None

                frequency, description = WORLDBANK_SERIES_METADATA.get(
                    indicator, ('', ''))
                out = pd.DataFrame(rows, columns=['Date', 'Value'])
                out['Symbol'] = symbol
                out['Series'] = indicator
                out['Name'] = name
                out['Unit'] = unit
                out['Source'] = 'World Bank'
                out['Frequency'] = frequency
                out['Description'] = description

                out = self._macro_normalize(out)
                out = out[out['Date'] >= start_date]
                return out if not out.empty else None
            except (requests.exceptions.RequestException, DownloadFailedError) as e:
                last_error = e
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    print(f"  [{symbol}] World Bank attempt {attempt + 1}/"
                          f"{self.MACRO_MAX_RETRIES} failed: {e}. "
                          f"Retrying in {retry_delay:.0f}s.", flush=True)
                    time.sleep(retry_delay)

        raise DownloadFailedError(
            f"World Bank download failed for {indicator} after "
            f"{self.MACRO_MAX_RETRIES} attempts: {last_error}")

    def download_yahoo_series(self, symbol: str, ticker: str, name: str, unit: str,
                              start_date: Optional[datetime.date]) -> Optional[pd.DataFrame]:
        """Downloads daily closes for one Yahoo Finance ticker.

        `start_date=None` fetches the full available history.
        """
        try:
            import yfinance as yf
        except ImportError as e:
            raise DownloadFailedError(
                "yfinance is not installed — run 'pip install yfinance'") from e

        raw = None
        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            try:
                handle = yf.Ticker(ticker)
                if start_date is None:
                    raw = handle.history(period="max", interval="1d", auto_adjust=False)
                else:
                    raw = handle.history(start=start_date.isoformat(), interval="1d",
                                         auto_adjust=False)
                break
            except Exception as e:
                last_error = e
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
        if raw is None:
            raise DownloadFailedError(
                f"Yahoo download failed for {ticker}: {last_error}")
        if raw.empty:
            return None

        try:
            frame = raw.copy()
            if isinstance(frame.columns, pd.MultiIndex):
                # yfinance emits (field, ticker) columns when grouping is active
                frame.columns = [c[0] if isinstance(c, tuple) else c for c in frame.columns]

            price_col = self._pick_column(frame.columns, ('close', 'adj close', 'adjclose'))
            if price_col is None:
                raise DownloadFailedError(
                    f"No close column for {ticker}: {list(frame.columns)}")

            prices = frame[price_col]
            if isinstance(prices, pd.DataFrame):
                prices = prices.iloc[:, 0]

            index = pd.to_datetime(frame.index, errors='coerce')
            if getattr(index, 'tz', None) is not None:
                index = index.tz_localize(None)

            out = pd.DataFrame({
                'Date': index,
                'Value': pd.to_numeric(prices.to_numpy(), errors='coerce'),
            })
            out['Symbol'] = symbol
            out['Series'] = ticker
            out['Name'] = name
            out['Unit'] = unit
            out['Source'] = 'Yahoo'
            out['Frequency'] = 'Daily'
            out['Description'] = YAHOO_SERIES_DESCRIPTIONS.get(ticker, '')

            out = self._macro_normalize(out)
            if start_date is not None:
                out = out[out['Date'] >= start_date]
            return out if not out.empty else None
        except DownloadFailedError:
            raise
        except Exception as e:
            raise DownloadFailedError(
                f"Parse error for Yahoo ticker {ticker}: {e}") from e

    FBIL_CHUNK_DAYS = 366  # FBIL is asked for at most a year of one product per request

    def download_fbil_product(self, product: str, start_date: datetime.date) -> list:
        """Every row FBIL publishes for one product from `start_date` to today.

        The public API behind fbil.org.in takes ISO dates and answers with a JSON
        list; ranges are requested a year at a time, each retried with backoff.
        """
        rows = []
        chunk_start, today = start_date, datetime.date.today()
        while chunk_start <= today:
            chunk_end = min(chunk_start + datetime.timedelta(days=self.FBIL_CHUNK_DAYS - 1), today)
            rows.extend(self._fbil_request(product, chunk_start, chunk_end))
            chunk_start = chunk_end + datetime.timedelta(days=1)
        return rows

    def _fbil_request(self, product: str, start_date: datetime.date,
                      end_date: datetime.date) -> list:
        url = f"{FBIL_API_URL}/{product}/fetchfiltered"
        params = {'fromDate': start_date.isoformat(), 'toDate': end_date.isoformat(),
                  'authenticated': 'false'}
        headers = {'User-Agent': HEADERS['User-Agent'], 'Accept': 'application/json',
                   'Referer': 'https://www.fbil.org.in/'}
        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            try:
                response = requests.get(url, params=params, headers=headers,
                                        timeout=60 + attempt * 15)
                response.raise_for_status()
                try:
                    payload = response.json()
                except ValueError as e:
                    raise DownloadFailedError(f"FBIL returned non-JSON for {product}: {e}") from e
                if not isinstance(payload, list):
                    raise DownloadFailedError(
                        f"Unexpected FBIL response for {product}: {str(payload)[:160]}")
                return payload
            except (requests.exceptions.RequestException, DownloadFailedError) as e:
                last_error = e
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    print(f"  [FBIL {product}] attempt {attempt + 1}/{self.MACRO_MAX_RETRIES} "
                          f"failed: {e}. Retrying in {2 ** attempt}s.", flush=True)
                    time.sleep(2 ** attempt)
        raise DownloadFailedError(
            f"FBIL download failed for {product} {start_date}..{end_date} after "
            f"{self.MACRO_MAX_RETRIES} attempts: {last_error}")

    def _fbil_frame(self, rows: list, symbol: str, product: str, field: Optional[str],
                    value: Optional[str], name: str, unit: str) -> pd.DataFrame:
        """One FBIL benchmark from a product's rows; a date published twice keeps its latest fixing.

        Labels match ignoring spaces and case: FBIL printed 'INR/1 USD' for 'INR / 1 USD'
        on some days of 2021.
        """
        def label(text):
            return re.sub(r'\s+', '', str(text)).casefold()
        selected = [row for row in rows if isinstance(row, dict)
                    and (field is None or label(row.get(field, '')) == label(value))]
        frame = pd.DataFrame({
            'Date': [str(row.get('processRunDate') or '')[:10] for row in selected],
            'Value': [row.get('rate') for row in selected],
            'Published': [str(row.get('displayTime') or '') for row in selected],
        })
        out = frame.sort_values('Published', kind='stable')[['Date', 'Value']].copy()
        out['Symbol'] = symbol
        out['Series'] = product if field is None else f"{product}: {value}"
        out['Name'] = name
        out['Unit'] = unit
        out['Source'] = 'FBIL'
        out['Frequency'] = 'Daily'
        out['Description'] = FBIL_SERIES_DESCRIPTIONS.get(symbol, '')
        return self._macro_normalize(out)

    def download_bis_series(self, definition: dict, start_date: datetime.date) -> pd.DataFrame:
        """One BIS policy-rate series from `start_date` as Date/Value, retried with backoff."""
        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            try:
                return japan_macro.download_bis_series(definition, start_date)
            except (requests.exceptions.RequestException, ValueError, KeyError) as error:
                last_error = error
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    print(f"  [{definition['symbol']}] BIS attempt {attempt + 1}/"
                          f"{self.MACRO_MAX_RETRIES} failed: {error}. Retrying in {2 ** attempt}s.",
                          flush=True)
                    time.sleep(2 ** attempt)
        raise DownloadFailedError(f"BIS download failed for {definition['series']}: {last_error}")

    def download_cm_bhavcopy(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Equity (Capital Market) Bhavcopy for a given date."""
        if date >= UDIFF_START_DATE:
            # UDiFF Format — try archive first, fallback to Reports API
            url = f"{ARCHIVE_URL}/content/cm/BhavCopy_NSE_CM_0_0_0_{date.strftime('%Y%m%d')}_F_0000.csv.zip"
            try:
                content = self._download_file(url, referer=ALL_REPORTS_URL)
            except (HTTP403Error, DownloadFailedError):
                content = None

            if not content:
                report_name = "CM-UDiFF Common Bhavcopy Final (zip)"
                archives = [{"name": report_name, "type": "archives", "category": "capital-market", "section": "equities"}]
                archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
                api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
                content = self._download_file(api_url, referer=ALL_REPORTS_URL)
        else:
            # Legacy Archive Format — try archive first, fallback to Reports API on 403
            url = f"{ARCHIVE_URL}/content/historical/EQUITIES/{date.strftime('%Y')}/{date.strftime('%b').upper()}/cm{date.strftime('%d%b%Y').upper()}bhav.csv.zip"
            try:
                content = self._download_file(url, referer=ALL_REPORTS_URL)
            except (HTTP403Error, DownloadFailedError):
                # Fallback: try Reports API for older dates
                report_name = "CM-UDiFF Common Bhavcopy Final (zip)"
                archives = [{"name": report_name, "type": "archives", "category": "capital-market", "section": "equities"}]
                archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
                api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
                try:
                    content = self._download_file(api_url, referer=ALL_REPORTS_URL)
                except (HTTP403Error, DownloadFailedError):
                    raise  # Both sources failed

        if not content:
            return None

        try:
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                csv_filename = z.namelist()[0]
                with z.open(csv_filename) as f:
                    df = pd.read_csv(f)
                    return self._clean_cm_data(df, date)
        except DownloadFailedError:
            raise
        except Exception as e:
            print(f"Error parsing CM Bhavcopy for {date}: {e}")
            raise DownloadFailedError(f"Parse error for CM Bhavcopy {date}: {e}") from e

    def download_fo_bhavcopy(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Derivatives (F&O) Bhavcopy for a given date."""
        if date >= UDIFF_START_DATE:
            # UDiFF Format — try archive first, fallback to Reports API
            url = f"{ARCHIVE_URL}/content/fo/BhavCopy_NSE_FO_0_0_0_{date.strftime('%Y%m%d')}_F_0000.csv.zip"
            try:
                content = self._download_file(url, referer=ALL_REPORTS_URL)
            except (HTTP403Error, DownloadFailedError):
                content = None

            if not content:
                report_name = "F&O - UDiFF Common Bhavcopy Final (zip)"
                archives = [{"name": report_name, "type": "archives", "category": "derivatives", "section": "derivatives"}]
                archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
                api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=derivatives&mode=single"
                content = self._download_file(api_url, referer=ALL_REPORTS_URL)
        else:
            # Legacy Archive Format — try archive first, fallback to Reports API on 403
            url = f"{ARCHIVE_URL}/content/historical/DERIVATIVES/{date.strftime('%Y')}/{date.strftime('%b').upper()}/fo{date.strftime('%d%b%Y').upper()}bhav.csv.zip"
            try:
                content = self._download_file(url, referer=ALL_REPORTS_URL)
            except (HTTP403Error, DownloadFailedError):
                # Fallback: try Reports API for older dates
                report_name = "F&O - UDiFF Common Bhavcopy Final (zip)"
                archives = [{"name": report_name, "type": "archives", "category": "derivatives", "section": "derivatives"}]
                archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
                api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=derivatives&mode=single"
                try:
                    content = self._download_file(api_url, referer=ALL_REPORTS_URL)
                except (HTTP403Error, DownloadFailedError):
                    raise  # Both sources failed

        if not content:
            return None

        try:
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                csv_filename = z.namelist()[0]
                with z.open(csv_filename) as f:
                    df = pd.read_csv(f)
                    return self._clean_fo_data(df, date)
        except DownloadFailedError:
            raise
        except Exception as e:
            print(f"Error parsing FO Bhavcopy for {date}: {e}")
            raise DownloadFailedError(f"Parse error for FO Bhavcopy {date}: {e}") from e

    def download_indices_report(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Indices data for a given date.

        Primary: ind_close_all CSV (has index OHLC, PE, PB, DY).
        Fallback: PR zip (contains stock-level data, less useful for indices).
        """
        # Try ind_close_all first — has the exact index data we need
        url = f"{ARCHIVE_URL}/content/indices/ind_close_all_{date.strftime('%d%m%Y')}.csv"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        if content:
            try:
                df = pd.read_csv(
                    io.BytesIO(content),
                    skipinitialspace=True,
                    on_bad_lines='skip',
                )
                if df is not None and not df.empty:
                    return self._clean_indices_data(df, date)
            except Exception as e:
                print(f"Error parsing Indices ind_close_all for {date}: {e}")

        # Fallback: PR zip
        url = f"{ARCHIVE_URL}/archives/equities/bhavcopy/pr/PR{date.strftime('%d%m%y')}.zip"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            raise

        if not content:
            return None

        try:
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                all_files = z.namelist()
                target_csv = None

                # Try exact patterns first
                for pattern in [
                    f"Pr{date.strftime('%d%m%y')}.csv",
                    f"PR{date.strftime('%d%m%y')}.csv",
                    f"pr{date.strftime('%d%m%y')}.csv",
                ]:
                    if pattern in all_files:
                        target_csv = pattern
                        break

                # Case-insensitive search
                if target_csv is None:
                    date_str = date.strftime('%d%m%y')
                    matches = [n for n in all_files if n.lower() == f"pr{date_str}.csv"]
                    if matches:
                        target_csv = matches[0]

                # Broader search: any CSV with "pr" prefix and the date digits
                if target_csv is None:
                    date_str = date.strftime('%d%m%y')
                    matches = [n for n in all_files if date_str in n and n.lower().endswith('.csv')
                               and n.lower().startswith('pr')]
                    if matches:
                        target_csv = matches[0]

                # Last resort: pick the largest CSV
                if target_csv is None:
                    csv_files = [n for n in all_files if n.lower().endswith('.csv')]
                    if csv_files:
                        target_csv = max(csv_files, key=lambda n: z.getinfo(n).file_size)

                if target_csv is None:
                    return None

                with z.open(target_csv) as f:
                    raw_bytes = f.read()

                df = None
                for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
                    try:
                        df = pd.read_csv(
                            io.BytesIO(raw_bytes),
                            skipinitialspace=True,
                            on_bad_lines='skip',
                            encoding=encoding
                        )
                        break
                    except (UnicodeDecodeError, UnicodeError):
                        continue
                    except Exception:
                        break

                if df is None:
                    raise DownloadFailedError(f"Could not decode Indices PR CSV for {date}")
                if df.empty:
                    return None

                df = df.head(100)
                return self._clean_indices_data(df, date)
        except zipfile.BadZipFile:
            raise DownloadFailedError(f"Corrupt ZIP for Indices PR {date}")
        except DownloadFailedError:
            raise
        except Exception as e:
            print(f"Error parsing Indices PR for {date}: {e}")
            raise DownloadFailedError(f"Parse error for Indices PR {date}: {e}") from e

    # --- New Report Downloads ---

    def download_short_selling(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Short Selling report for a given date."""
        # Try direct archive URL first
        url = f"{ARCHIVE_URL}/archives/equities/shortSelling/shortselling_{date.strftime('%d%m%Y')}.csv"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        # Fallback: try Reports API
        if not content:
            archives = [{"name": "CM - Short Selling", "type": "archives", "category": "capital-market", "section": "equities"}]
            archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
            api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
            content = self._download_file(api_url, referer=ALL_REPORTS_URL)

        if not content:
            return None
        return self._parse_report_content(content, date, self._clean_short_selling_data, "Short Selling")

    def download_daily_volatility(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Daily Volatility report for a given date."""
        # Try direct archive URL first
        url = f"{ARCHIVE_URL}/archives/nsccl/volt/CMVOLT_{date.strftime('%d%m%Y')}.CSV"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        # Fallback: try Reports API
        if not content:
            archives = [{"name": "CM - Daily Volatility", "type": "archives", "category": "capital-market", "section": "equities"}]
            archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
            api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
            content = self._download_file(api_url, referer=ALL_REPORTS_URL)

        if not content:
            return None
        return self._parse_report_content(content, date, self._clean_volatility_data, "Daily Volatility")

    def download_market_activity(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Market Activity Report for a given date."""
        # Try direct archive URL first (format: MADDMMYY.csv)
        url = f"{ARCHIVE_URL}/archives/equities/mkt/MA{date.strftime('%d%m%y')}.csv"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        # Fallback: try Reports API
        if not content:
            archives = [{"name": "CM - Market Activity Report", "type": "archives", "category": "capital-market", "section": "equities"}]
            archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
            api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
            content = self._download_file(api_url, referer=ALL_REPORTS_URL)

        if not content:
            return None
        return self._parse_report_content(content, date, self._clean_market_activity_data, "Market Activity")

    def download_price_band(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Price Band changes from next trade date report."""
        # Try direct archive URL first
        url = f"{ARCHIVE_URL}/content/equities/eq_band_changes_{date.strftime('%d%m%Y')}.csv"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        # Fallback: try Reports API
        if not content:
            archives = [{"name": "CM - Price Band changes (for Next day)", "type": "archives", "category": "capital-market", "section": "equities"}]
            archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
            api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
            content = self._download_file(api_url, referer=ALL_REPORTS_URL)

        if not content:
            return None
        return self._parse_report_content(content, date, self._clean_price_band_data, "Price Band")

    def download_pe_ratio(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads PE Ratio report for a given date.

        The archive URL (PE_DDMMYY.csv) no longer exists on NSE.
        Uses the Reports API directly, which works for recent dates.
        """
        # Reports API is the only working source for PE data
        archives = [{"name": "PE Ratio", "type": "archives", "category": "capital-market", "section": "equities"}]
        archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
        api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
        try:
            content = self._download_file(api_url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        if not content:
            return None
        return self._parse_report_content(content, date, self._clean_pe_ratio_data, "PE Ratio")

    def download_corp_bonds(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Corporate Bonds Traded Report for a given date."""
        # Try direct archive URL first
        url = f"{ARCHIVE_URL}/archives/debt/cbm/cbm_trd{date.strftime('%Y%m%d')}.csv"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        # Fallback: try Reports API
        if not content:
            archives = [{"name": "CBM - Bhavcopy for the day", "type": "archives", "category": "debt", "section": "debt"}]
            archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
            api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=debt&mode=single"
            content = self._download_file(api_url, referer=ALL_REPORTS_URL)

        if not content:
            return None
        return self._parse_report_content(content, date, self._clean_corp_bonds_data, "Corporate Bonds")

    def download_delivery_positions(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads Security-wise Delivery Positions for a given date.

        Legacy format is a DAT file (comma or pipe delimited with record type markers).
        """
        # Try direct archive URL first (works for all dates)
        url = f"{ARCHIVE_URL}/archives/equities/mto/MTO_{date.strftime('%d%m%Y')}.DAT"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        # Fallback: try Reports API
        if not content:
            archives = [{"name": "CM - Security-wise Delivery Positions", "type": "archives", "category": "capital-market", "section": "equities"}]
            archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
            api_url = f"{BASE_URL}/api/reports?archives={archives_str}&date={date.strftime('%d-%b-%Y')}&type=equities&mode=single"
            content = self._download_file(api_url, referer=ALL_REPORTS_URL)

        if not content:
            return None
        return self._parse_delivery_content(content, date)

    def download_wdm_daily(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads WDM Daily Report (ZIP containing multiple files) for a given date.

        The ZIP contains multiple CSV/DAT files.  Each sub-file is read,
        cleaned, and tagged with Symbol = 'Debt_{file name without dates}'
        (Debt_trd_sett, Debt_add, Debt_mat).  All
        sub-files are concatenated into a single DataFrame so the normal
        merge pipeline can split them back into per-symbol processed files.

        Archive URL format: dlyDDMMYYYY.zip
        """
        ALL_REPORTS_DEBT_URL = f"{BASE_URL}/all-reports-debt"

        # Try direct archive URL first
        url = f"{ARCHIVE_URL}/archives/debt/wdm/dly{date.strftime('%d%m%Y')}.zip"
        try:
            content = self._download_file(url, referer=ALL_REPORTS_DEBT_URL)
        except (HTTP403Error, DownloadFailedError):
            content = None

        # Fallback: try Reports API
        if not content:
            archives = [{"name": "WDM - Daily Reports", "type": "archives",
                         "category": "debt", "section": "debt"}]
            archives_str = urllib.parse.quote(json.dumps(archives, separators=(',', ':')))
            api_url = (f"{BASE_URL}/api/reports?archives={archives_str}"
                       f"&date={date.strftime('%d-%b-%Y')}&type=debt&mode=single")
            content = self._download_file(api_url, referer=ALL_REPORTS_DEBT_URL)

        if not content:
            return None

        return self._parse_wdm_zip(content, date)

    def _parse_wdm_zip(self, content: bytes, date: datetime.date) -> Optional[pd.DataFrame]:
        """Extracts all CSV/DAT files from a WDM Daily ZIP and returns them
        as a single DataFrame with Symbol = 'Debt_{file name without dates}'
        (Debt_add, Debt_mat, Debt_trd_sett), so each sub-file is one time series.

        Raises DownloadFailedError if the ZIP cannot be read.
        Returns None if the ZIP is empty or contains no data.
        """
        try:
            if content[:2] != b'PK':
                # Not a ZIP — try to read as plain CSV
                df = self._read_csv_with_encoding(content)
                if df is None or df.empty:
                    return None
                df = self._clean_wdm_subfile(df, date, 'Debt_daily')
                return df

            all_dfs = []
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                data_files = [n for n in z.namelist()
                              if n.lower().endswith(('.csv', '.dat', '.txt'))
                              and not n.startswith('__')]
                if not data_files:
                    # Try all files
                    data_files = [n for n in z.namelist() if not n.startswith('__')]

                for fname in data_files:
                    try:
                        with z.open(fname) as f:
                            raw_bytes = f.read()
                        if not raw_bytes.strip():
                            continue

                        # Issue lists open with a title line; their header is the next line.
                        first_line = raw_bytes.split(b'\n', 1)[0].decode('latin-1')
                        titled = any(WDM_TITLE.match(field.strip().strip('"'))
                                     for field in first_line.split(','))
                        df = self._read_csv_with_encoding(raw_bytes, skiprows=1 if titled else 0)
                        if df is None:
                            continue
                        df = df.dropna(how='all')
                        if df.empty:
                            continue

                        df = self._clean_wdm_subfile(df, date, self._wdm_symbol(Path(fname).stem))
                        all_dfs.append(df)
                    except Exception as e:
                        print(f"  [WDM] Error parsing {fname} for {date}: {e}")
                        continue

            if not all_dfs:
                return None

            # Concatenate all sub-files — they may have different schemas;
            # pandas concat fills missing columns with NaN.
            combined = pd.concat(all_dfs, ignore_index=True)
            return combined if not combined.empty else None

        except zipfile.BadZipFile:
            raise DownloadFailedError(f"Corrupt ZIP for WDM Daily {date}")
        except DownloadFailedError:
            raise
        except Exception as e:
            print(f"Error parsing WDM Daily for {date}: {e}")
            raise DownloadFailedError(f"Parse error for WDM Daily {date}: {e}") from e

    # --- Market-regime pillar reports (one file per day) ---

    def download_participant_oi(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads NSE's F&O participant-wise open interest for a given date (Pillar 1)."""
        url = f"{ARCHIVE_URL}/content/nsccl/fao_participant_oi_{date.strftime('%d%m%Y')}.csv"
        content = self._download_file(url, referer=f"{BASE_URL}/all-reports-derivatives")
        if not content:
            return None
        return self._parse_participant_oi(content, date)

    def _parse_participant_oi(self, content: bytes, date: datetime.date) -> Optional[pd.DataFrame]:
        """One row per participant (Client, DII, FII, Pro, TOTAL) of long/short contract counts.

        The CSV opens with a title line naming its date ("... as on Dec 10, 2026"); the
        header follows. A file titled with another date is not stored (None).
        """
        text = content.decode('utf-8-sig', errors='replace')
        lines = text.splitlines()
        header = next((i for i, line in enumerate(lines)
                       if line.split(',', 1)[0].strip().strip('"').strip().lower()
                       in ('client type', 'client_type')), None)
        if header is None:
            raise DownloadFailedError(f"No header row in Participant OI for {date}")
        stated = re.search(r'as on\s+([A-Za-z]+\s+\d{1,2},\s*\d{4})', ' '.join(lines[:header]),
                           re.IGNORECASE)
        if stated:
            for fmt in ('%b %d, %Y', '%B %d, %Y'):
                try:
                    stated_date = datetime.datetime.strptime(
                        re.sub(r'\s+', ' ', stated.group(1)), fmt).date()
                except ValueError:
                    continue
                if stated_date != date:
                    print(f"  [Participant OI] File for {date} is dated {stated_date}; not stored.")
                    return None
                break
        try:
            df = pd.read_csv(io.StringIO('\n'.join(lines[header:])), dtype=str,
                             skipinitialspace=True, on_bad_lines='skip')
        except Exception as e:
            raise DownloadFailedError(f"Parse error for Participant OI {date}: {e}") from e
        df.columns = [str(c).strip() for c in df.columns]
        df = df.rename(columns={df.columns[0]: 'Symbol'})
        df = df.drop(columns=[c for c in df.columns if c.startswith('Unnamed') and df[c].isna().all()])
        df['Symbol'] = df['Symbol'].fillna('').astype(str).str.strip()
        df = df[df['Symbol'] != ''].copy()
        # One processed file per participant (Windows file names ignore case); other
        # labels, such as a note line, would become file names, so they are left out.
        known = df['Symbol'].str.upper().isin(PARTICIPANT_NAMES)
        if not known.all():
            print(f"  [Participant OI] {date}: left out unknown rows "
                  f"{df.loc[~known, 'Symbol'].tolist()[:3]}", flush=True)
        df = df[known].copy()
        if df.empty:
            return None
        df['Symbol'] = df['Symbol'].str.upper().map(PARTICIPANT_NAMES)
        for col in df.columns.drop('Symbol'):
            df[col] = pd.to_numeric(df[col].str.replace(',', '', regex=False).str.strip(),
                                    errors='coerce')
        df.insert(0, 'Date', date)
        return df.reset_index(drop=True)

    def download_gift_nifty(self, date: datetime.date) -> Optional[pd.DataFrame]:
        """Downloads GIFT Nifty futures from the NSE IX bhavcopies for a given date (Pillar 3).

        Rows from the full-day file are stored as GIFTNIFTY and rows from the session-1
        file as GIFTNIFTY_S1. The full-day file appears only after the night session
        closes at 2:45 AM IST, so a day with only the session-1 file is retried for
        GIFTNIFTY_PUBLISH_GRACE_DAYS before its session-1 rows are stored alone.
        """
        stamp = date.strftime('%d%m%y')
        full = self._download_file(f"{NSEIX_REPORT_URL}/G_T1_Bhavcopy_FO_{stamp}.CSV",
                                   referer=NSEIX_REPORTS_PAGE)
        session1 = self._download_file(f"{NSEIX_REPORT_URL}/G_T_Bhavcopy_FO_{stamp}.CSV",
                                       referer=NSEIX_REPORTS_PAGE)
        if (full is None and session1 is not None
                and (datetime.date.today() - date).days <= GIFTNIFTY_PUBLISH_GRACE_DAYS):
            raise DownloadFailedError(f"NSE IX full-day bhavcopy for {date} is not published yet")
        frames = [self._parse_gift_nifty(content, date, symbol)
                  for content, symbol in ((full, 'GIFTNIFTY'), (session1, 'GIFTNIFTY_S1'))
                  if content]
        frames = [frame for frame in frames if frame is not None]
        return pd.concat(frames, ignore_index=True) if frames else None

    def _parse_gift_nifty(self, content: bytes, date: datetime.date,
                          symbol: str) -> Optional[pd.DataFrame]:
        """GIFT Nifty contracts (FUTIDXNIFTY<expiry>) of one NSE IX futures bhavcopy.

        Untraded contracts carry zero open/high/low and no close, as NSE IX prints them.
        Value is in US dollars.
        """
        df = self._read_csv_with_encoding(content, dtype=str)
        if df is None:
            raise DownloadFailedError(f"Could not decode NSE IX bhavcopy for {date}")
        df.columns = [str(c).strip().upper() for c in df.columns]
        if 'CONTRACT_D' not in df.columns:
            raise DownloadFailedError(
                f"Unexpected NSE IX bhavcopy layout for {date}: {list(df.columns)[:6]}")
        expiry = df['CONTRACT_D'].astype(str).str.strip().str.upper().str.extract(GIFTNIFTY_CONTRACT)['expiry']
        rows = df[expiry.notna()]
        if rows.empty:
            return None
        out = pd.DataFrame({
            'Date': date, 'Symbol': symbol, 'Instrument': 'FUTIDX',
            'Expiry': pd.to_datetime(expiry[rows.index], format='%d-%b-%Y').dt.date,
        })
        columns = {'PREVIOUS_S': 'Prev Settle', 'OPEN_PRICE': 'Open', 'HIGH_PRICE': 'High',
                   'LOW_PRICE': 'Low', 'CLOSE_PRIC': 'Close', 'SETTLEMENT': 'Settle Price',
                   'NET_CHANGE': 'Pct Change', 'OI_NO_CON': 'Open Int',
                   'TRADED_QUA': 'Traded Qty', 'TRD_NO_CON': 'Contracts', 'TRADED_VAL': 'Value'}
        for source, target in columns.items():
            out[target] = (pd.to_numeric(rows[source], errors='coerce')
                           if source in rows.columns else np.nan)
        return out.reset_index(drop=True)

    def _clean_cm_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Equity data.

        Handles both UDiFF format (from January 2024, TckrSymb/OpnPric columns)
        and legacy format (SYMBOL/OPEN columns) via a unified column mapping.
        """
        df.columns = [c.strip() for c in df.columns]

        # UDiFF + Legacy column mapping → standardised names
        mapping = {
            'TradDt': 'Date', 'TckrSymb': 'Symbol', 'SctySrs': 'Series',
            'OpnPric': 'Open', 'HghPric': 'High', 'LwPric': 'Low', 'ClsPric': 'Close',
            'LastPric': 'Last', 'PrvsClsgPric': 'Prev Close', 'TtlTradgVol': 'Volume',
            'TtlTrfVal': 'Turnover', 'TtlNbOfTxsExctd': 'Trades',
            'TIMESTAMP': 'Date', 'SYMBOL': 'Symbol', 'SERIES': 'Series',
            'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close',
            'LAST': 'Last', 'PREVCLOSE': 'Prev Close', 'TOTTRDQTY': 'Volume',
            'TOTTRDVAL': 'Turnover', 'TOTALITM': 'Trades'
        }
        df = df.rename(columns=mapping)
        
        if 'Symbol' not in df.columns:
            df['Symbol'] = 'UNKNOWN'
        else:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()

        # Select important columns (drop any extras from UDiFF/legacy format)
        cols = ['Date', 'Symbol', 'Series', 'Open', 'High', 'Low', 'Close', 'Last', 'Prev Close', 'Volume', 'Turnover']
        available_cols = [c for c in cols if c in df.columns]
        df = df[available_cols].copy()

        # Parse dates and coerce numeric columns
        df['Date'] = pd.to_datetime(df['Date']).dt.date
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Last', 'Prev Close', 'Volume', 'Turnover']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df

    def _clean_fo_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes F&O data.

        Handles both UDiFF format (from January 2024, FinInstrmTp/SttlmPric columns)
        and legacy format (INSTRUMENT/SETTLE_PR columns) via a unified column mapping.
        UDiFF rows keep UndrlygPric and NewBrdLotQty; OGN.load_derivatives turns
        them into Underlying Price and Lot Size and fills legacy rows' spot.
        """
        df.columns = [c.strip() for c in df.columns]
        
        mapping = {
            'TradDt': 'Date', 'TckrSymb': 'Symbol', 'FinInstrmTp': 'Instrument',
            'OpnPric': 'Open', 'HghPric': 'High', 'LwPric': 'Low', 'ClsPric': 'Close',
            'SttlmPric': 'Settle Price', 'OpnIntrst': 'Open Int', 'ChngInOpnIntrst': 'Change in OI',
            'TtlTradgVol': 'Contracts', 'TtlTrfVal': 'Value', 'XpryDt': 'Expiry',
            'StrkPric': 'Strike Price', 'OptnTp': 'Option type',
            'TIMESTAMP': 'Date', 'SYMBOL': 'Symbol', 'INSTRUMENT': 'Instrument',
            'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close',
            'SETTLE_PR': 'Settle Price', 'OPEN_INT': 'Open Int', 'CHG_IN_OI': 'Change in OI',
            'CONTRACTS': 'Contracts', 'VAL_INLAKH': 'Value', 'EXPIRY_DT': 'Expiry',
            'STRIKE_PR': 'Strike Price', 'OPTION_TYP': 'Option type'
        }
        df = df.rename(columns=mapping)

        if 'Symbol' not in df.columns:
            df['Symbol'] = 'UNKNOWN'
        else:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        
        df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True).dt.date
        df['Expiry'] = pd.to_datetime(df['Expiry'], format='mixed', dayfirst=True).dt.date
        
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Settle Price', 'Open Int', 'Change in OI', 'Contracts', 'Value', 'Strike Price']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        return df

    def _clean_indices_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Indices data from PR report.

        Handles varying column formats across different years of NSE PR reports.
        Uses fuzzy matching to find the symbol/name column regardless of header naming.
        Filters output to only known tracked indices (NIFTY, BANKNIFTY, etc.).
        """
        df.columns = [c.strip() for c in df.columns]

        mapping = {
            'Index Name': 'Symbol', 'Index Name ': 'Symbol',
            'INDEX_NAME': 'Symbol', 'Index': 'Symbol',
            'INDEX': 'Symbol', 'INDEX NAME': 'Symbol',
            'Index Date': 'Date', 'Date': 'Date', 'DATE': 'Date',
            'INDEX_DATE': 'Date', 'TRADING_DATE': 'Date',
            'Open Index Value': 'Open', 'High Index Value': 'High',
            'Low Index Value': 'Low', 'Closing Index Value': 'Close',
            'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close',
            'Open': 'Open', 'High': 'High', 'Low': 'Low', 'Close': 'Close',
            'Points Change': 'Change', 'Change(%)': 'Percent Change',
            'CHANGE': 'Change', '%CHANGE': 'Percent Change',
            'Volume': 'Volume', 'VOLUME': 'Volume',
            'Turnover (Rs. Cr.)': 'Turnover', 'TURNOVER': 'Turnover',
            'Turnover': 'Turnover',
            'P/E': 'PE', 'P/B': 'PB', 'Div Yield': 'DY',
            'PE': 'PE', 'PB': 'PB', 'DY': 'DY',
            # PR zip (the only source before ind_close_all, 2010-2011)
            'SECURITY': 'Symbol', 'OPEN_PRICE': 'Open', 'HIGH_PRICE': 'High',
            'LOW_PRICE': 'Low', 'CLOSE_PRICE': 'Close',
        }
        df = df.rename(columns=mapping)

        # If no 'Symbol' column found via mapping, try to detect it
        if 'Symbol' not in df.columns:
            # Look for any column that contains index-like names (first col is often the name)
            for col in df.columns:
                col_lower = col.lower()
                if any(keyword in col_lower for keyword in ['index', 'name', 'symbol']):
                    df = df.rename(columns={col: 'Symbol'})
                    break
            else:
                # Last resort: assume first column is the index name
                first_col = df.columns[0]
                # Check if first column has string values that look like index names
                sample = df[first_col].dropna().astype(str).head(5)
                if sample.str.contains('Nifty|NIFTY|nifty|S&P|CNX|BSE', case=False, regex=True).any():
                    df = df.rename(columns={first_col: 'Symbol'})
                else:
                    # Can't identify symbol column — skip this file
                    return pd.DataFrame()

        # If 'Date' column is missing (often is in PR files), add it
        if 'Date' not in df.columns:
            df['Date'] = date
        else:
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True, errors='coerce').dt.date

        # Standardize Symbol names. Matching ignores case because NSE has
        # printed the same index as "S&P CNX Nifty", "CNX Nifty" and "Nifty 50".
        df['Symbol'] = df['Symbol'].astype(str).str.strip().str.upper()
        df['Symbol'] = df['Symbol'].replace({
            'NIFTY 50': 'NIFTY', 'S&P CNX NIFTY': 'NIFTY', 'CNX NIFTY': 'NIFTY',
            'NIFTY BANK': 'BANKNIFTY', 'BANK NIFTY': 'BANKNIFTY', 'CNX BANK': 'BANKNIFTY',
            'NIFTY NEXT 50': 'NIFTYNEXT50', 'CNX NIFTY JUNIOR': 'NIFTYNEXT50',
            'NIFTY 500': 'NIFTY500', 'S&P CNX 500': 'NIFTY500', 'CNX 500': 'NIFTY500',
            'NIFTY MIDCAP 50': 'NIFTYMIDCAP50',
        })

        # Filter for known indices to avoid trash; PR files also carry
        # stock rows and extra columns, so keep the standard columns only.
        known_indices = ['NIFTY', 'BANKNIFTY', 'NIFTYNEXT50', 'NIFTY500', 'NIFTYMIDCAP50']
        df = df[df['Symbol'].isin(known_indices)]
        columns = ['Date', 'Symbol', 'Open', 'High', 'Low', 'Close', 'Change',
                   'Percent Change', 'Volume', 'Turnover', 'PE', 'PB', 'DY']
        return df[[c for c in columns if c in df.columns]].copy()

    # --- Clean functions for new report types ---

    def _clean_short_selling_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Short Selling data."""
        df.columns = [c.strip() for c in df.columns]
        mapping = {
            'Symbol Name': 'Symbol', 'Name of the Security': 'Symbol',
            'SYMBOL': 'Symbol', 'Symbol': 'Symbol',
            'NAME OF THE SECURITY': 'Symbol', 'Security Name': 'Security Name',
            'QTY Short Sold': 'Qty Short Sold', 'QTY OF SHORT SELL': 'Qty Short Sold',
            'Quantity Short Sold': 'Qty Short Sold', 'SHORT_SELL_QTY': 'Qty Short Sold',
            'Quantity': 'Qty Short Sold',
            'QTY Short Bought Back': 'Qty Short Buy', 'QTY OF SHORT BUY BACK': 'Qty Short Buy',
            'Quantity of Short Buying': 'Qty Short Buy', 'SHORT_BUY_QTY': 'Qty Short Buy',
            'DATE': 'Date', 'Date': 'Date', 'Trade Date': 'Date',
        }
        df = df.rename(columns=mapping)
        df = self._normalise_short_selling(df)
        if 'Date' not in df.columns:
            df['Date'] = date
        else:
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True, errors='coerce').dt.date
        if 'Symbol' in df.columns:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        else:
            df['Symbol'] = 'UNKNOWN'
        for col in ['Qty Short Sold', 'Qty Short Buy']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _clean_volatility_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Daily Volatility data."""
        df.columns = [c.strip() for c in df.columns]
        mapping = {
            'Date': 'Date', 'DATE': 'Date', 'TIMESTAMP': 'Date',
            'Symbol': 'Symbol', 'SYMBOL': 'Symbol', 'TckrSymb': 'Symbol',
            'Underlying': 'Symbol', 'UNDERLYING': 'Symbol',
            '%Change': 'Pct Change', 'Pct Change': 'Pct Change',
            'Daily Volatility': 'Daily Volatility', 'DAILY_VLTY': 'Daily Volatility',
            'Annualised Volatility': 'Annl Volatility', 'ANNL_VLTY': 'Annl Volatility',
            'Close Price': 'Close', 'CLOSE': 'Close', 'ClsPric': 'Close',
            'Prev Close': 'Prev Close', 'PREV_CL': 'Prev Close',
        }
        df = df.rename(columns=mapping)
        if 'Date' not in df.columns:
            df['Date'] = date
        else:
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True, errors='coerce').dt.date
        if 'Symbol' in df.columns:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        else:
            df['Symbol'] = 'UNKNOWN'
        for col in ['Daily Volatility', 'Annl Volatility', 'Pct Change', 'Close', 'Prev Close']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _clean_market_activity_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Market Activity Report data.

        This is market-wide data. If no symbol/category column exists,
        stored under Symbol='MARKET'.
        """
        df.columns = [c.strip() for c in df.columns]
        mapping = {
            'Category': 'Symbol', 'CATEGORY': 'Symbol', 'Segment': 'Symbol',
            'SEGMENT': 'Symbol', 'Market Type': 'Symbol', 'MARKET_TYPE': 'Symbol',
        }
        df = df.rename(columns=mapping)
        df = self._normalise_market_activity(df)
        if 'Symbol' not in df.columns:
            df['Symbol'] = 'MARKET'
        else:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        df['Date'] = date
        return df

    def _clean_price_band_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Price Band changes data."""
        df.columns = [c.strip() for c in df.columns]
        mapping = {
            'Symbol': 'Symbol', 'SYMBOL': 'Symbol', 'TckrSymb': 'Symbol',
            'Date': 'Date', 'DATE': 'Date',
            'Series': 'Series', 'SERIES': 'Series', 'SctySrs': 'Series',
            'Old Band': 'Old Band', 'FROM_BAND': 'Old Band', 'From': 'Old Band',
            'New Band': 'New Band', 'TO_BAND': 'New Band', 'To': 'New Band',
            'Applicable From': 'Effective Date', 'EFF_DATE': 'Effective Date',
        }
        df = df.rename(columns=mapping)
        if 'Date' not in df.columns:
            df['Date'] = date
        else:
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True, errors='coerce').dt.date
        if 'Symbol' in df.columns:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        else:
            df['Symbol'] = 'UNKNOWN'
        # Cast band columns to string to avoid mixed-type issues
        for col in ['Old Band', 'New Band']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()
        return df

    def _clean_pe_ratio_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes PE Ratio data."""
        df.columns = [c.strip() for c in df.columns]
        mapping = {
            'Index Name': 'Symbol', 'INDEX_NAME': 'Symbol', 'Symbol': 'Symbol',
            'SYMBOL': 'Symbol', 'INDEX NAME': 'Symbol', 'Index': 'Symbol',
            'Date': 'Date', 'DATE': 'Date',
            'P/E': 'PE', 'P/B': 'PB', 'Div Yield': 'DY',
            'PE': 'PE', 'PB': 'PB', 'DY': 'DY',
            'SYMBOL P/E': 'PE', 'ADJUSTED P/E': 'Adjusted PE',
        }
        df = df.rename(columns=mapping)
        if 'Date' not in df.columns:
            df['Date'] = date
        else:
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True, errors='coerce').dt.date
        if 'Symbol' in df.columns:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        else:
            df['Symbol'] = 'UNKNOWN'
        for col in ['PE', 'PB', 'DY']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _clean_corp_bonds_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Corporate Bonds Traded Report data."""
        df.columns = [c.strip() for c in df.columns]
        mapping = {
            'ISIN': 'Symbol', 'Isin': 'Symbol', 'ISIN No': 'Symbol', 'ISIN No.': 'Symbol',
            'Security': 'Security Name', 'SECURITY': 'Security Name',
            'Security Description': 'Security Name',
            'Date': 'Date', 'DATE': 'Date', 'Trade Date': 'Date', 'TRADE_DATE': 'Date',
            'TRADED_VALUE': 'Traded Value', 'Traded Value': 'Traded Value',
            'TRADED_QTY': 'Traded Qty', 'Traded Quantity': 'Traded Qty',
            'No. of Trades': 'No of Trades', 'NUM_TRADES': 'No of Trades',
        }
        df = df.rename(columns=mapping)
        if 'Date' not in df.columns:
            df['Date'] = date
        else:
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True, errors='coerce').dt.date
        if 'Symbol' in df.columns:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        else:
            df['Symbol'] = 'UNKNOWN'
        for col in ['Traded Value', 'Traded Qty', 'No of Trades']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Blanket fix: coerce ALL remaining object columns to numeric or string.
        # Corporate Bonds CSVs have many columns (e.g. Last Trade Yield (YTM))
        # that arrive as mixed float/str, causing pyarrow serialisation errors.
        for col in df.columns:
            if df[col].dtype == object and col not in ('Date', 'Symbol', 'Security Name'):
                converted = pd.to_numeric(df[col], errors='coerce')
                if converted.notna().sum() >= df[col].notna().sum() * 0.5:
                    df[col] = converted
                else:
                    df[col] = df[col].astype(str)
        return df

    def _clean_delivery_data(self, df: pd.DataFrame, date: datetime.date) -> pd.DataFrame:
        """Standardizes Security-wise Delivery Positions data.

        DAT format has: Record Type, Symbol, Series, Qty Traded,
        Deliverable Qty, % of Deliverable to Traded.
        Record type 20 = data rows (10 = header, 30 = trailer).
        """
        df.columns = [c.strip() for c in df.columns]

        # Filter for data rows if Record Type column exists
        for col in df.columns:
            col_lower = col.lower()
            if 'record' in col_lower or col_lower in ('rec type', 'rec_type', 'rectype'):
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df = df[df[col] == 20].copy()
                df = df.drop(columns=[col])
                break

        mapping = {
            'SYMBOL': 'Symbol', 'Symbol': 'Symbol', 'NAME OF SECURITY': 'Symbol',
            'Name of Security': 'Symbol',
            'TckrSymb': 'Symbol', 'NAME': 'Symbol',
            'SERIES': 'Series', 'Series': 'Series', 'SctySrs': 'Series',
            'QUANTITY TRADED': 'Qty Traded', 'QTY_TRADED': 'Qty Traded',
            'Qty Traded': 'Qty Traded', 'TtlTradgVol': 'Qty Traded',
            'Quantity Traded': 'Qty Traded',
            'DELIVERABLE QTY': 'Deliverable Qty', 'DELIVERABLE_QTY': 'Deliverable Qty',
            'Deliverable Qty(Demat)': 'Deliverable Qty', 'DlvrblQty': 'Deliverable Qty',
            'Deliverable Qty': 'Deliverable Qty',
            'Deliverable Quantity(gross across client level)': 'Deliverable Qty',
            '% OF DELIVERABLE QTY TO TRADED QTY': 'Delivery Pct',
            'DELV_PER': 'Delivery Pct', 'DELV_PERC': 'Delivery Pct',
            'Delivery Pct': 'Delivery Pct', '% Dly Qt to Traded Qty': 'Delivery Pct',
            'PctgDlvryQty': 'Delivery Pct',
            '% of Deliverable Quantity to Traded Quantity': 'Delivery Pct',
            'DATE': 'Date', 'Date': 'Date', 'TIMESTAMP': 'Date',
        }
        df = df.rename(columns=mapping)

        # Drop helper columns
        for drop_col in ['Sr No']:
            if drop_col in df.columns:
                df = df.drop(columns=[drop_col])

        if 'Date' not in df.columns:
            df['Date'] = date
        else:
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True, errors='coerce').dt.date
        if 'Symbol' in df.columns:
            df['Symbol'] = df['Symbol'].astype(str).str.strip()
        else:
            df['Symbol'] = 'UNKNOWN'
        for col in ['Qty Traded', 'Deliverable Qty', 'Delivery Pct']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _clean_wdm_subfile(self, df: pd.DataFrame, date: datetime.date, symbol_name: str) -> pd.DataFrame:
        """Standardizes a single sub-file from a WDM Daily ZIP.

        Sets Symbol = symbol_name (e.g. 'Debt_trd_sett') so the merge
        pipeline writes each sub-file to its own processed parquet.
        Attempts to parse any Date column found; falls back to the
        download date if none exists.
        """
        df.columns = [c.strip() for c in df.columns]

        # Try to identify and parse a date column
        date_col_found = False
        for col in df.columns:
            col_lower = col.lower()
            if col_lower in ('date', 'trade date', 'trade_date', 'timestamp',
                             'trading date', 'trd_dt', 'trddt', 'traddttm'):
                df = df.rename(columns={col: 'Date'})
                df['Date'] = pd.to_datetime(df['Date'], format='mixed',
                                            dayfirst=True, errors='coerce').dt.date
                date_col_found = True
                break

        if not date_col_found:
            df['Date'] = date

        df['Symbol'] = symbol_name

        # Convert numeric-looking columns; ensure no mixed-type object columns
        # remain (pyarrow cannot serialise them to parquet).
        for col in df.columns:
            if col in ('Date', 'Symbol'):
                continue
            if df[col].dtype == object:
                converted = pd.to_numeric(df[col], errors='coerce')
                # Only apply if >50% of non-null values converted successfully
                if converted.notna().sum() > 0.5 * df[col].notna().sum():
                    df[col] = converted
                else:
                    df[col] = df[col].astype(str)

        return df

    # --- Layout fixes shared by the cleaners and the merge (for older raw days) ---

    @staticmethod
    def _is_blank(values: pd.Series) -> pd.Series:
        """True where a cell is missing or holds the text the merge writes for a missing value."""
        return values.isna() | values.astype(str).str.strip().isin(BLANK_TEXT)

    @staticmethod
    def _wdm_symbol(stem: str) -> str:
        """Debt_{file name without its dates}: add20261019 -> Debt_add, trd1910_sett -> Debt_trd_sett."""
        name = re.sub(r'_+', '_', re.sub(r'\d+', '', stem)).strip('_')
        return f"Debt_{name or 'daily'}"

    @classmethod
    def _normalise_market_activity(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Stores the column NSE heads with the report date (e.g. '19-Oct-2026') as 'Details'."""
        dated = [c for c in df.columns if MARKET_ACTIVITY_DATE_HEADER.match(str(c).strip())]
        if not dated:
            return df
        sources = (['Details'] if 'Details' in df.columns else []) + dated
        details = df[sources[0]]
        for col in sources[1:]:
            details = details.where(~cls._is_blank(details), df[col])
        position = sum(1 for c in df.columns[:list(df.columns).index(sources[0])] if c not in sources)
        df = df.drop(columns=sources)
        df.insert(position, 'Details', details)
        return df

    @classmethod
    def _normalise_short_selling(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Takes the symbol from 'Security Symbol', the header older reports used.

        Earlier versions did not map it, so those days were stored under UNKNOWN.
        """
        if 'Security Symbol' not in df.columns:
            return df
        df = df.copy()
        if 'Symbol' in df.columns:
            unknown = cls._is_blank(df['Symbol']) | df['Symbol'].astype(str).str.strip().eq('UNKNOWN')
            df['Symbol'] = df['Symbol'].where(~unknown, df['Security Symbol'])
        else:
            df['Symbol'] = df['Security Symbol']
        df['Symbol'] = df['Symbol'].astype(str).str.strip()
        return df.drop(columns=['Security Symbol'])

    @classmethod
    def _normalise_wdm(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Gives a WDM day saved by an earlier version the layout the parser now produces.

        Symbols lose their dates (Debt_add20261019 -> Debt_add). The issue lists,
        read with their title line as the header, get their real column names
        back and lose the header row stored among the data. A list is left as it
        is unless its stored header row confirms the known layout and no other
        column holds data for it.
        """
        if 'Symbol' not in df.columns:
            return df
        df = df.copy()
        df['Symbol'] = [cls._wdm_symbol(str(s)[len('Debt_'):]) if str(s).startswith('Debt_') else s
                        for s in df['Symbol']]
        numbered = set()
        for col in df.columns:
            match = re.fullmatch(r'Unnamed: (\d+)', str(col))
            if match:
                numbered.add(int(match.group(1)))
        for title in [c for c in df.columns if WDM_TITLE.match(str(c))]:
            kind = WDM_TITLE.match(str(title)).group(1).lower()
            header = WDM_ISSUE_HEADERS[kind]
            rows = df['Symbol'].eq(WDM_ISSUE_SYMBOLS[kind])
            gaps = [p for p in range(len(header)) if p not in numbered]
            if len(gaps) != 1 or not rows.any():
                continue
            columns = [title if p == gaps[0] else f'Unnamed: {p}' for p in range(len(header))]
            part = df.loc[rows]
            others = [c for c in part.columns if c not in columns + ['Date', 'Symbol']]
            if others and not part[others].apply(cls._is_blank).all(axis=None):
                continue
            stored_header = (part[columns[0]].astype(str).str.strip().eq('ST')
                             & part[columns[1]].astype(str).str.strip().eq('Security'))
            if not stored_header.any():
                continue
            part = part.loc[~stored_header, columns + ['Date', 'Symbol']]
            part = part.rename(columns=dict(zip(columns, header)))
            part = part.loc[~part[header].apply(cls._is_blank).all(axis=1)]
            df = pd.concat([df.loc[~rows], part], ignore_index=True)
        return df

    @classmethod
    def _normalise_raw_frame(cls, df: pd.DataFrame, raw_prefix: str) -> pd.DataFrame:
        """Gives a raw day saved by an earlier version the layout the cleaners now produce."""
        if raw_prefix == 'ma':
            return cls._normalise_market_activity(df)
        if raw_prefix == 'ss':
            return cls._normalise_short_selling(df)
        if raw_prefix == 'wdm':
            return cls._normalise_wdm(df)
        return df

    @classmethod
    def _drop_blank_columns(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Drops columns a symbol never fills (a WDM day holds every sub-file's columns)."""
        blank = [c for c in df.columns if c not in ('Date', 'Symbol') and cls._is_blank(df[c]).all()]
        return df.drop(columns=blank) if blank else df

    def update_processed_data(self, df: pd.DataFrame, target_dir: Path, group_col: str = 'Symbol'):
        """Appends new data to per-symbol Parquet files.

        Groups the input DataFrame by `group_col`, then for each group:
        - If a parquet file already exists, concatenates and deduplicates.
        - Otherwise, creates a new file.

        Deduplication keys depend on the data type (Equity vs Derivatives).
        """
        if df is None or df.empty:
            return

        for name, group in df.groupby(group_col):
            file_path = target_dir / f"{name}.parquet"
            if file_path.exists():
                # Append to existing file: concat → dedup → sort
                existing_df = pd.read_parquet(file_path, engine='pyarrow')
                # pd.concat automatically handles differing columns
                combined_df = pd.concat([existing_df, group], ignore_index=True)
                combined_df = self._deduplicate(combined_df)
                combined_df = combined_df.sort_values('Date')
                combined_df.to_parquet(file_path, engine='pyarrow', compression='zstd', index=False)
            else:
                # Create new file for this symbol
                group = group.sort_values('Date')
                group.to_parquet(file_path, engine='pyarrow', compression='zstd', index=False)

    MERGE_WORKERS = 12  # Parallel threads for writing per-symbol parquet files

    @staticmethod
    def _dedup_keys(df: pd.DataFrame, raw_prefix: Optional[str] = None) -> List[str]:
        """Identity columns that make a row unique within a processed file.

        Derivatives carry many rows per date (strike x expiry x option type),
        and a cash-market symbol can trade in several series on one date (EQ
        plus bond or block-deal series), so Date alone, or Date and Symbol,
        would collapse distinct rows. Reports in KEYLESS_PREFIXES compare every
        column.
        """
        if raw_prefix in KEYLESS_PREFIXES:
            return list(df.columns)
        keys = ['Date']
        for extra_key in ['Symbol', 'Series', 'Instrument', 'Expiry', 'Strike Price', 'Option type']:
            if extra_key in df.columns:
                keys.append(extra_key)
        return keys

    @staticmethod
    def _drop_superseded_legacy_rows(df: pd.DataFrame) -> pd.DataFrame:
        """Keeps only the UDiFF copy of an F&O symbol-day stored in both layouts.

        NSE published 1 Jan-5 Jul 2024 in both layouts and their instrument
        codes differ (FUTIDX vs IDF), so identity keys never match the two
        copies of a day. The UDiFF copy lists the same contracts and adds the
        underlying price and lot size. Only legacy (FUT*/OPT*) rows of a
        symbol-day that also has UDiFF rows are dropped.
        """
        if df.empty or not {'Instrument', 'Date'}.issubset(df.columns):
            return df
        udiff = df['Instrument'].isin(UDIFF_FO_INSTRUMENTS)
        if not udiff.any():
            return df
        cutoff = pd.Timestamp(LEGACY_LAST_DATE)
        days = [day for day in pd.unique(df.loc[udiff, 'Date'])
                if pd.notna(day) and pd.Timestamp(day) <= cutoff]
        if not days:
            return df
        on_days = df['Date'].isin(days).to_numpy()
        candidates = df[on_days]
        groups = [candidates[column].to_numpy() for column in ('Symbol', 'Date') if column in candidates.columns]
        has_udiff = pd.Series(udiff.to_numpy()[on_days]).groupby(groups, dropna=False).transform('any').to_numpy()
        legacy = candidates['Instrument'].astype(str).str.strip().str.startswith(('FUT', 'OPT'), na=False).to_numpy()
        drop = np.zeros(len(df), dtype=bool)
        drop[np.flatnonzero(on_days)[legacy & has_udiff]] = True
        return df[~drop].copy() if drop.any() else df

    @classmethod
    def _deduplicate(cls, df: pd.DataFrame, raw_prefix: Optional[str] = None) -> pd.DataFrame:
        """Drops rows that repeat an already stored row, keeping the newest copy."""
        df = cls._drop_superseded_legacy_rows(df)
        return df.drop_duplicates(subset=cls._dedup_keys(df, raw_prefix), keep='last')

    @staticmethod
    def _restore_date_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Normalises Date/Expiry to datetime.date objects.

        Earlier runs stored these columns as ISO text, and pandas 3 reads text
        as the `str` dtype rather than `object`, so a column can arrive as
        text, datetime64 or a text/date mix. Any of these breaks sorting and
        comparison against the datetime.date values the cleaners produce.
        Raises instead of silently blanking a value that is not a date.
        """
        for col in DATE_COLUMNS:
            if col not in df.columns:
                continue
            values = df[col]
            if pd.api.types.infer_dtype(values, skipna=True) in ('date', 'empty'):
                continue
            parsed = pd.to_datetime(values, errors='coerce', format='ISO8601')
            missing = parsed.isna() & values.notna()
            if missing.any():
                text = values[missing].astype(str).str.strip().str.lower()
                bad = values[missing][~text.isin(['', 'nan', 'none', 'nat', '<na>', 'null'])]
                if not bad.empty:
                    raise ValueError(f"{len(bad)} unparseable {col} value(s), e.g. {bad.iloc[0]!r}")
            df[col] = parsed.dt.date
        return df

    @staticmethod
    def _write_parquet_atomic(data, path: Path):
        """Writes a DataFrame or Arrow table so `path` always holds a complete file.

        The rows go to a temporary file beside `path`, which replaces it only after
        the writer reports every row written. A crash, or a lock OneDrive or a virus
        scanner holds on `path`, leaves the previous file untouched.
        """
        table = data if isinstance(data, pa.Table) else pa.Table.from_pandas(data, preserve_index=False)
        temp = path.with_name(path.name + '.tmp')
        try:
            written = []
            pq.write_table(table, temp, compression='zstd', metadata_collector=written)
            if not written or written[0].num_rows != table.num_rows:
                raise OSError(f"incomplete write of {path.name}")
            for attempt in range(REPLACE_ATTEMPTS):
                try:
                    os.replace(temp, path)
                    return
                except PermissionError:
                    if attempt == REPLACE_ATTEMPTS - 1:
                        raise
                    time.sleep(0.5 * (attempt + 1))
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def _is_text_type(arrow_type) -> bool:
        return pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)

    @classmethod
    def _missing_cells(cls, n: int, arrow_type, object_text: bool) -> pa.ChunkedArray:
        """What the pandas merge writes for a column a row does not have."""
        cells = pa.nulls(n, arrow_type)
        if object_text and cls._is_text_type(arrow_type):
            # pandas 2 holds text as objects, and the merge's astype(str) turns NaN into 'nan'.
            cells = pc.fill_null(cells, pa.scalar('nan', arrow_type))
        return pa.chunked_array([cells], type=arrow_type)

    @classmethod
    def _append_tables(cls, stored: pa.Table, new_rows: pa.Table) -> Optional[pa.Table]:
        """Stored rows followed by new rows, typed as the pandas merge would write them.

        Mirrors pd.concat([stored, new]) and the merge's text conversion: a column
        one side lacks is empty there (the text 'nan' under pandas 2), an integer
        column new to the file becomes float, and integers join a float column.
        Returns None when pandas would retype a stored column instead.
        """
        object_text = pd.Series(['x']).dtype == object
        old_schema, new_schema = stored.schema, new_rows.schema
        if (len(set(old_schema.names)) != len(old_schema.names)
                or len(set(new_schema.names)) != len(new_schema.names)):
            return None
        for name in DATE_COLUMNS:
            for schema in (old_schema, new_schema):
                if name in schema.names and not pa.types.is_date32(schema.field(name).type):
                    return None
        fields, old_columns, new_columns = [], [stored[c] for c in old_schema.names], []
        for field in old_schema:
            if field.name in new_schema.names:
                new_type = new_schema.field(field.name).type
                same = new_type.equals(field.type) or (
                    cls._is_text_type(new_type) and cls._is_text_type(field.type))
                widened = pa.types.is_floating(field.type) and pa.types.is_integer(new_type)
                if not (same or widened):
                    return None
                new_columns.append(new_rows[field.name].cast(field.type))
            elif (cls._is_text_type(field.type) or pa.types.is_floating(field.type)
                  or pa.types.is_date32(field.type)):
                new_columns.append(cls._missing_cells(new_rows.num_rows, field.type, object_text))
            else:
                return None
            fields.append(field.remove_metadata())
        for name in [c for c in new_schema.names if c not in old_schema.names]:
            new_type = new_schema.field(name).type
            if pa.types.is_integer(new_type):
                target = pa.float64()
            elif (cls._is_text_type(new_type) or pa.types.is_floating(new_type)
                  or pa.types.is_date32(new_type)):
                target = new_type
            else:
                return None
            fields.append(pa.field(name, target))
            old_columns.append(cls._missing_cells(stored.num_rows, target, object_text))
            new_columns.append(new_rows[name].cast(target))
        schema = pa.schema(fields)
        new_part = pa.Table.from_arrays(new_columns, schema=schema)
        if schema.equals(old_schema.remove_metadata()):
            metadata = old_schema.metadata
        else:
            # Columns or types changed: pandas metadata as to_parquet writes it.
            metadata = pa.Table.from_pandas(new_part.slice(0, 1).to_pandas(), schema=schema,
                                            preserve_index=False).schema.metadata
        schema = schema.with_metadata(metadata)
        return pa.concat_tables([pa.Table.from_arrays(old_columns, schema=schema),
                                 pa.Table.from_arrays(new_columns, schema=schema)])

    @classmethod
    def _append_newer_rows(cls, file_path: Path, new_data: pd.DataFrame) -> bool:
        """Appends rows dated after a stored file's history without loading it into pandas.

        Writes what the pandas merge would write for such rows, but the stored
        history stays Arrow data instead of being converted to Python objects,
        re-checked and re-typed on every run. Returns False, with the file
        untouched, when the pandas merge has to decide: dates overlapping the
        stored history, or a stored column pandas would retype.
        """
        stored = pq.read_table(file_path)
        if ('Date' not in stored.column_names or stored.num_rows == 0
                or not pa.types.is_date32(stored.schema.field('Date').type)):
            return False
        new_first = new_data['Date'].min()
        if not isinstance(new_first, datetime.date) or isinstance(new_first, datetime.datetime):
            return False
        stored_last = pc.max(stored['Date']).as_py()
        if stored_last is None or not new_first > stored_last:
            return False
        try:
            new_rows = pa.Table.from_pandas(new_data.sort_values('Date'), preserve_index=False)
            combined = cls._append_tables(stored, new_rows)
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
            return False
        if combined is None:
            return False
        cls._write_parquet_atomic(combined, file_path)
        return True

    @staticmethod
    def _raw_day(name: str):
        """(day, is_extra_copy) of a raw file name; any other name is a day of its own."""
        match = RAW_DAY_FILE.match(name)
        return (match.group('day'), bool(match.group('copy'))) if match else (name, False)

    @staticmethod
    def _one_copy_per_day(df: pd.DataFrame, file_day: np.ndarray, file_is_copy: np.ndarray) -> pd.DataFrame:
        """Keeps one raw file's rows per raw day when several copies of a day merge together.

        Copies of a day (sync conflicts) would otherwise be stored twice. Rows are
        grouped by the day in their file's name, never by their Date column: a
        short-sale report lists trades dated a week earlier, so two different
        reports can share a Date and both must be kept. `file_day` and
        `file_is_copy` map each file's position in the batch (`__raw_file`) to its
        day and to whether its name marks a copy. The rows come from the original
        file name when it has any, otherwise from the last copy. The legacy/UDiFF
        rule runs first, so a UDiFF copy still replaces a legacy original.
        """
        if '__raw_file' not in df.columns:
            return df
        rank = df['__raw_file'].to_numpy()
        day = file_day[rank]
        sources = pd.Series(rank).groupby(day).transform('nunique').to_numpy()
        preference = file_is_copy[rank] * len(file_day) - rank.astype(np.int64)
        best = pd.Series(preference).groupby(day).transform('min').to_numpy()
        keep = (sources <= 1) | (preference == best)
        return df.loc[keep].drop(columns='__raw_file')

    def merge_raw_to_processed(self, raw_dir: Path, raw_prefix: str, target_dir: Path, label: str, group_col: str = 'Symbol'):
        """Merges raw day-parquet files from disk into per-symbol processed files.

        Strategy for speed and memory safety:
        1. Process files in mega-batches (MERGE_MEGA_BATCH files each) to
           bound memory usage.  Each mega-batch does the full read → consolidate
           → write cycle.  Stamp file is updated after each mega-batch so
           progress is preserved if a crash occurs.
        2. Within each mega-batch, read raw files in parallel (READER_THREADS).
        3. Pre-consolidate per-symbol data and cast dtypes once (not per-write).
        4. Fast append: rows dated after a symbol's stored history are appended
           with pyarrow (_append_newer_rows), so the history is not converted
           to pandas, re-checked and re-typed on every run. Overlapping dates
           and type changes go through the pandas merge with dedup + sort.
        5. Write per-symbol files in parallel threads (I/O bound, releases GIL).
           Every write goes to a temporary file that replaces the old file only
           when complete, so an interrupted run never truncates a file.
        6. Per-mega-batch timeout (MERGE_TIMEOUT_S): if exceeded, the batch is
           skipped and an error is printed, but the script continues.
        7. Raw days saved by earlier versions are read in the current layout
           (_normalise_raw_frame), and several copies of one day (sync
           conflicts) contribute one copy per symbol and day.
        """
        # --- Phase 0: Retry previously failed symbol writes ---
        retry_dir = raw_dir / ".retry"
        if retry_dir.exists():
            retry_files = sorted(retry_dir.glob("*.parquet"))
            if retry_files:
                print(f"  [{label}] Retrying {len(retry_files)} previously failed symbols...", flush=True)
                retry_ok = 0
                retry_fail = 0
                for rf in retry_files:
                    symbol = rf.stem
                    try:
                        new_data = pd.read_parquet(rf, engine='pyarrow')
                        new_data = self._restore_date_columns(new_data)
                        # Coerce object columns to clean types
                        for col in new_data.columns:
                            if new_data[col].dtype == object and col not in DATE_COLUMNS:
                                conv = pd.to_numeric(new_data[col], errors='coerce')
                                if conv.notna().sum() >= new_data[col].notna().sum() * 0.5:
                                    new_data[col] = conv
                                else:
                                    new_data[col] = new_data[col].astype(str)
                        file_path = target_dir / f"{symbol}.parquet"
                        if file_path.exists():
                            existing = pd.read_parquet(file_path, engine='pyarrow')
                            existing = self._restore_date_columns(existing)
                            combined = pd.concat([existing, new_data], ignore_index=True)
                            combined = self._deduplicate(combined, raw_prefix)
                            combined = combined.sort_values('Date')
                            del existing
                        else:
                            combined = self._drop_superseded_legacy_rows(new_data).sort_values('Date')
                        # Coerce again after concat with existing (may re-introduce mixed types)
                        for col in combined.columns:
                            if combined[col].dtype == object and col not in DATE_COLUMNS:
                                conv = pd.to_numeric(combined[col], errors='coerce')
                                if conv.notna().sum() >= combined[col].notna().sum() * 0.5:
                                    combined[col] = conv
                                else:
                                    combined[col] = combined[col].astype(str)
                        self._write_parquet_atomic(combined, file_path)
                        rf.unlink()
                        retry_ok += 1
                    except Exception as e:
                        retry_fail += 1
                        if retry_fail <= 3:
                            print(f"    Retry failed for {symbol}: {e}")
                if retry_ok:
                    print(f"  [{label}] Retried {retry_ok} symbols successfully.", flush=True)
                if retry_fail:
                    print(f"  [{label}] {retry_fail} retries still failing.", flush=True)
                # Clean up empty retry dir
                remaining = list(retry_dir.glob("*.parquet"))
                if not remaining:
                    try:
                        retry_dir.rmdir()
                    except Exception:
                        pass

        raw_files = sorted(raw_dir.glob(f"{raw_prefix}_*.parquet"))
        if not raw_files:
            print(f"  [{label}] No raw files to merge.", flush=True)
            return

        # Track which raw files have already been merged via a stamp file.
        # The stamp records the set of raw filenames that have been processed.
        stamp_file = raw_dir / f".merged_{raw_prefix}.txt"
        already_merged = set()
        if stamp_file.exists():
            try:
                already_merged = set(stamp_file.read_text().strip().splitlines())
            except Exception:
                pass

        files_to_merge = [f for f in raw_files if f.name not in already_merged]

        if not files_to_merge:
            print(f"  [{label}] All raw files already merged.", flush=True)
            return

        total_files = len(files_to_merge)
        t0 = time.time()
        print(f"  [{label}] Merging {total_files} raw files...", flush=True)
        copies = [f.name for f in files_to_merge if self._raw_day(f.name)[1]]
        if copies:
            print(f"  [{label}] {len(copies)} raw files are extra copies of a day (e.g. sync "
                  f"conflicts), such as '{copies[0]}'; one copy per symbol and day is merged.",
                  flush=True)

        MERGE_MEGA_BATCH = 500    # Files per mega-batch (memory control)
        MERGE_TIMEOUT_S = 120     # Max seconds per mega-batch before giving up
        READ_CHUNK = 200          # Files per read chunk within a mega-batch
        READER_THREADS = 8        # Parallel readers within each chunk
        total_symbols_written = 0
        total_appended = 0

        for mega_start in range(0, total_files, MERGE_MEGA_BATCH):
            mega_end = min(mega_start + MERGE_MEGA_BATCH, total_files)
            mega_files = files_to_merge[mega_start:mega_end]
            mega_t0 = time.time()
            # Tag rows with their file only when this batch holds several copies of a day.
            batch_days = [self._raw_day(f.name)[0] for f in mega_files]
            tag_sources = len(set(batch_days)) < len(batch_days)
            file_rank = {f.name: rank for rank, f in enumerate(mega_files)}
            day_ids = {day: i for i, day in enumerate(dict.fromkeys(batch_days))}
            file_day = np.array([day_ids[day] for day in batch_days])
            file_is_copy = np.array([self._raw_day(f.name)[1] for f in mega_files])

            try:
                # --- Phase 1: Read raw files in chunks with parallel I/O ---
                symbol_new_data: Dict[str, List[pd.DataFrame]] = {}
                read_errors = 0

                def _read_one(f: Path):
                    try:
                        frame = self._normalise_raw_frame(pd.read_parquet(f, engine='pyarrow'), raw_prefix)
                        if tag_sources:
                            frame['__raw_file'] = np.int16(file_rank[f.name])
                        return frame
                    except Exception as e:
                        return e

                for chunk_start in range(0, len(mega_files), READ_CHUNK):
                    # Timeout check
                    if time.time() - mega_t0 > MERGE_TIMEOUT_S:
                        print(f"  [{label}] Merge timeout ({MERGE_TIMEOUT_S}s) exceeded "
                              f"during read phase at file {mega_start + chunk_start}/{total_files}. "
                              f"Remaining files will be retried next run.", flush=True)
                        raise TimeoutError("merge read timeout")

                    chunk_end = min(chunk_start + READ_CHUNK, len(mega_files))
                    chunk_files = mega_files[chunk_start:chunk_end]

                    with ThreadPoolExecutor(max_workers=READER_THREADS) as reader_pool:
                        results = list(reader_pool.map(_read_one, chunk_files))

                    chunk_dfs = []
                    for i, result in enumerate(results):
                        if isinstance(result, Exception):
                            read_errors += 1
                            if read_errors <= 3:
                                print(f"  [{label}] Error reading {chunk_files[i].name}: {result}")
                        elif result is not None:
                            chunk_dfs.append(result)
                    del results

                    if not chunk_dfs:
                        continue

                    combined = pd.concat(chunk_dfs, ignore_index=True)
                    del chunk_dfs

                    if combined.empty:
                        del combined
                        continue

                    if group_col not in combined.columns:
                        print(f"  [{label}] Warning: '{group_col}' missing — setting to 'UNKNOWN'.")
                        combined[group_col] = 'UNKNOWN'

                    for name, group in combined.groupby(group_col):
                        symbol_new_data.setdefault(name, []).append(group)

                    del combined

                    progress_file = mega_start + chunk_end
                    if progress_file < total_files:
                        elapsed = time.time() - t0
                        print(f"  [{label}] Read {progress_file}/{total_files} raw files ({elapsed:.1f}s)...", flush=True)

                if not symbol_new_data:
                    # No data in this mega-batch — still mark as merged
                    already_merged |= {f.name for f in mega_files}
                    try:
                        stamp_file.write_text('\n'.join(sorted(already_merged)))
                    except Exception:
                        pass
                    continue

                # Timeout check before consolidation
                if time.time() - mega_t0 > MERGE_TIMEOUT_S:
                    print(f"  [{label}] Merge timeout ({MERGE_TIMEOUT_S}s) before consolidation. "
                          f"Skipping batch {mega_start}-{mega_end}, retry next run.", flush=True)
                    del symbol_new_data
                    continue

                # --- Phase 1.5: Pre-consolidate per-symbol DataFrames ---
                for name in list(symbol_new_data.keys()):
                    dfs = symbol_new_data[name]
                    merged = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
                    # Raw files from older runs hold Expiry as text.
                    merged = self._restore_date_columns(merged)
                    # Two copies of one F&O day (e.g. a sync-conflict file) may differ in layout.
                    merged = self._drop_superseded_legacy_rows(merged)
                    merged = self._one_copy_per_day(merged, file_day, file_is_copy)
                    if raw_prefix == 'wdm':
                        merged = self._drop_blank_columns(merged)
                    for col in merged.columns:
                        if merged[col].dtype == object and col not in DATE_COLUMNS:
                            # Try numeric first (handles mixed float/str columns)
                            converted = pd.to_numeric(merged[col], errors='coerce')
                            if converted.notna().sum() >= merged[col].notna().sum() * 0.5:
                                merged[col] = converted
                            else:
                                merged[col] = merged[col].astype(str)
                    symbol_new_data[name] = merged
                    del dfs

                num_symbols = len(symbol_new_data)
                read_elapsed = time.time() - t0
                if read_errors > 3:
                    print(f"  [{label}] ({read_errors - 3} more read errors suppressed)")
                print(f"  [{label}] Batch {mega_start}-{mega_end}: {len(mega_files)} files, "
                      f"{num_symbols} symbols, read in {time.time() - mega_t0:.1f}s. Writing...", flush=True)

                # --- Phase 2: Write each processed file ONCE, in parallel ---
                write_errors = []
                appended = []

                def _merge_and_write(item):
                    name, new_data = item
                    file_path = target_dir / f"{name}.parquet"
                    merged = None
                    try:
                        if file_path.exists() and self._append_newer_rows(file_path, new_data):
                            appended.append(name)
                            return
                        if file_path.exists():
                            existing = pd.read_parquet(file_path, engine='pyarrow')
                            existing = self._restore_date_columns(existing)
                            new_min_date = new_data['Date'].min()
                            existing_max_date = existing['Date'].max()
                            if new_min_date > existing_max_date:
                                new_sorted = new_data.sort_values('Date')
                                merged = pd.concat([existing, new_sorted], ignore_index=True)
                                del new_sorted
                            else:
                                merged = pd.concat([existing, new_data], ignore_index=True)
                                merged = self._deduplicate(merged, raw_prefix)
                                merged = merged.sort_values('Date')
                            del existing
                        else:
                            merged = new_data.sort_values('Date')
                        del new_data
                        # Safety net: coerce any remaining mixed-type object columns
                        # so pyarrow can serialise without "Expected bytes / got float"
                        for col in merged.columns:
                            if merged[col].dtype == object and col not in DATE_COLUMNS:
                                conv = pd.to_numeric(merged[col], errors='coerce')
                                if conv.notna().sum() >= merged[col].notna().sum() * 0.5:
                                    merged[col] = conv
                                else:
                                    merged[col] = merged[col].astype(str)
                        self._write_parquet_atomic(merged, file_path)
                        del merged
                    except Exception as e:
                        write_errors.append(f"{name}: {e}")
                        # Save failed data so it can be retried on next run
                        try:
                            retry_dir = raw_dir / ".retry"
                            retry_dir.mkdir(exist_ok=True)
                            save_df = merged if merged is not None else new_data
                            for c in save_df.columns:
                                if save_df[c].dtype == object and c not in DATE_COLUMNS:
                                    save_df[c] = save_df[c].astype(str)
                            self._write_parquet_atomic(save_df, retry_dir / f"{name}.parquet")
                        except Exception:
                            pass  # best-effort retry save

                with ThreadPoolExecutor(max_workers=self.MERGE_WORKERS) as pool:
                    list(pool.map(_merge_and_write, symbol_new_data.items()))

                total_symbols_written += num_symbols
                total_appended += len(appended)
                del symbol_new_data

                if write_errors:
                    for err in write_errors[:5]:
                        print(f"  [{label}] Write error: {err}")

                # Update stamp after each mega-batch (crash-safe)
                already_merged |= {f.name for f in mega_files}
                try:
                    stamp_file.write_text('\n'.join(sorted(already_merged)))
                except Exception as e:
                    print(f"  [{label}] Warning: could not update merge stamp: {e}")

                batch_elapsed = time.time() - mega_t0
                print(f"  [{label}] Batch {mega_start}-{mega_end} complete in {batch_elapsed:.1f}s "
                      f"({num_symbols} symbols written, {len(appended)} by fast append).", flush=True)

            except TimeoutError:
                # Already printed message above — just skip this batch
                pass
            except MemoryError:
                print(f"  [{label}] Out of memory during merge batch {mega_start}-{mega_end}. "
                      f"Skipping — will retry next run with smaller data.", flush=True)
                try:
                    del symbol_new_data
                except NameError:
                    pass
                import gc; gc.collect()
            except Exception as e:
                print(f"  [{label}] Merge error in batch {mega_start}-{mega_end}: "
                      f"{type(e).__name__}: {e}", flush=True)
                try:
                    del symbol_new_data
                except NameError:
                    pass

        elapsed = time.time() - t0
        print(f"  [{label}] Merge complete: {total_files} files → {total_symbols_written} symbol-writes "
              f"({total_appended} by fast append) in {elapsed:.1f}s", flush=True)

    # --- Concurrent download helpers ---
    DOWNLOAD_DELAY = 0.3  # Delay between scheduling downloads (seconds)

    def _download_day_cm(self, day: datetime.date) -> tuple:
        """Download CM bhavcopy for one day. Returns (day, df_or_None)."""
        df = self.download_cm_bhavcopy(day)
        return (day, df)

    def _download_day_fo(self, day: datetime.date) -> tuple:
        """Download FO bhavcopy for one day. Returns (day, df_or_None)."""
        df = self.download_fo_bhavcopy(day)
        return (day, df)

    def _download_day_idx(self, day: datetime.date) -> tuple:
        """Download Indices report for one day. Returns (day, df_or_None)."""
        df = self.download_indices_report(day)
        return (day, df)

    def _download_day_ss(self, day: datetime.date) -> tuple:
        """Download Short Selling report for one day. Returns (day, df_or_None)."""
        df = self.download_short_selling(day)
        return (day, df)

    def _download_day_vol(self, day: datetime.date) -> tuple:
        """Download Daily Volatility report for one day. Returns (day, df_or_None)."""
        df = self.download_daily_volatility(day)
        return (day, df)

    def _download_day_ma(self, day: datetime.date) -> tuple:
        """Download Market Activity report for one day. Returns (day, df_or_None)."""
        df = self.download_market_activity(day)
        return (day, df)

    def _download_day_pb(self, day: datetime.date) -> tuple:
        """Download Price Band report for one day. Returns (day, df_or_None)."""
        df = self.download_price_band(day)
        return (day, df)

    def _download_day_pe(self, day: datetime.date) -> tuple:
        """Download PE Ratio report for one day. Returns (day, df_or_None)."""
        df = self.download_pe_ratio(day)
        return (day, df)

    def _download_day_cb(self, day: datetime.date) -> tuple:
        """Download Corporate Bonds report for one day. Returns (day, df_or_None)."""
        df = self.download_corp_bonds(day)
        return (day, df)

    def _download_day_del(self, day: datetime.date) -> tuple:
        """Download Delivery Positions report for one day. Returns (day, df_or_None)."""
        df = self.download_delivery_positions(day)
        return (day, df)

    def _download_day_wdm(self, day: datetime.date) -> tuple:
        """Download WDM Daily Report for one day. Returns (day, df_or_None)."""
        df = self.download_wdm_daily(day)
        return (day, df)

    def _download_day_poi(self, day: datetime.date) -> tuple:
        """Download F&O participant-wise open interest for one day. Returns (day, df_or_None)."""
        df = self.download_participant_oi(day)
        return (day, df)

    def _download_day_gift(self, day: datetime.date) -> tuple:
        """Download GIFT Nifty (NSE IX) futures for one day. Returns (day, df_or_None)."""
        df = self.download_gift_nifty(day)
        return (day, df)

    NODATA_RETRY_SAMPLE = 10  # Number of random .nodata days to retry per category

    @staticmethod
    def _pick_column(columns, candidates) -> Optional[str]:
        """Case- and whitespace-insensitive column lookup."""
        lookup = {str(c).strip().lower(): c for c in columns}
        for candidate in candidates:
            if candidate in lookup:
                return lookup[candidate]
        return None

    @staticmethod
    def _macro_normalize(df: Optional[pd.DataFrame]) -> pd.DataFrame:
        """Coerces any macro frame to MACRO_COLUMNS with date/float typing.

        Guards the ratio join, where a datetime64 'Date' in one file and a
        python-date 'Date' in another would silently match nothing. Metadata
        is normalized to single-line Python strings for parquet and charts.
        """
        if df is None or df.empty:
            return pd.DataFrame(columns=MACRO_COLUMNS)

        out = df.copy()
        for col in MACRO_COLUMNS:
            if col not in out.columns:
                out[col] = pd.NA
        out = out[MACRO_COLUMNS]

        dates = pd.to_datetime(out['Date'], errors='coerce', utc=True)
        out['Date'] = dates.dt.tz_convert(None).dt.normalize()
        values = out['Value']
        if (pd.api.types.is_object_dtype(values.dtype)
                or pd.api.types.is_string_dtype(values.dtype)):
            values = values.astype(str).str.replace(',', '', regex=False).str.strip()
        out['Value'] = pd.to_numeric(values, errors='coerce')

        out = out[out['Date'].notna() & out['Value'].notna()].copy()
        if out.empty:
            return pd.DataFrame(columns=MACRO_COLUMNS)

        out['Date'] = out['Date'].dt.date
        for col in MACRO_STRING_COLUMNS:
            text = out[col].astype('string').fillna('')
            out[col] = (text.str.normalize('NFKC')
                             .str.replace(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]',
                                          ' ', regex=True)
                             .str.replace(r'\s+', ' ', regex=True)
                             .str.strip()
                             .astype(object))
        return (out.drop_duplicates(subset=['Date'], keep='last')
                   .sort_values('Date')
                   .reset_index(drop=True))

    def _macro_read(self, symbol: str) -> Optional[pd.DataFrame]:
        """Reads a stored Macro series, or None if absent/unreadable/empty."""
        path = MACRO_PROCESSED / f"{symbol}.parquet"
        if not path.exists():
            return None
        try:
            stored = pd.read_parquet(path, engine='pyarrow')
        except Exception as e:
            print(f"  [{symbol}] Could not read stored file ({e}) — rebuilding.", flush=True)
            return None
        normalized = self._macro_normalize(stored)
        return normalized if not normalized.empty else None

    def _macro_read_strict(self, symbol: str) -> Optional[pd.DataFrame]:
        """A stored Macro series, None only when absent or empty; an unreadable file raises.

        For history a source cannot resend (latest-day snapshots, RBI-stamped days),
        where rebuilding from None would replace the file with the newest rows only.
        """
        path = MACRO_PROCESSED / f"{symbol}.parquet"
        if not path.exists():
            return None
        normalized = self._macro_normalize(pd.read_parquet(path, engine='pyarrow'))
        return normalized if not normalized.empty else None

    @staticmethod
    def _macro_incremental_start(
            existing: Optional[pd.DataFrame],
            overlap_days: int = MACRO_REFRESH_OVERLAP_DAYS) -> Optional[datetime.date]:
        """Start date for an incremental refresh, or None when no history exists."""
        if existing is None or existing.empty or 'Date' not in existing.columns:
            return None
        last = pd.Timestamp(existing['Date'].max())
        return (last - pd.Timedelta(days=overlap_days)).date()

    @staticmethod
    def _macro_frequency(stored: pd.DataFrame, declared: str = '') -> str:
        """`declared`, else the stored Frequency, else the frequency the dates' spacing shows.

        FRED's daily and weekly series store no Frequency, so their spacing decides.
        """
        labels = [declared, stored['Frequency'].iloc[-1] if 'Frequency' in stored.columns else '']
        for label in labels:
            if label in MACRO_RECHECK_HOURS:
                return label
        gaps = pd.to_datetime(pd.Series(stored['Date'].tail(13))).diff().dt.days.dropna()
        step = gaps.median() if not gaps.empty else 1
        for frequency, longest in (('Daily', 4), ('Weekly', 10), ('Monthly', 45), ('Quarterly', 135)):
            if step <= longest:
                return frequency
        return 'Annual'

    @staticmethod
    def _macro_is_fresh(last: datetime.date, frequency: str,
                        checked: Optional[datetime.datetime], now: datetime.datetime) -> bool:
        """Whether a series whose newest observation is `last` can skip its download at `now`.

        It is stale, and downloaded, when it was never checked, or last checked
        MACRO_REVISION_RECHECK_DAYS ago (revisions), or when a newer observation may exist:
        - Daily: the newest day was fetched before it settled (MACRO_SETTLE_HOURS), as a
          market still trading keeps changing it; or the next weekday has begun.
        - Otherwise the next period has ended. An observation dated the 1st (FRED's monthly,
          quarterly and annual dates) covers the period that starts then; others end theirs.
        A due observation may not be published yet, so it is looked for once per
        MACRO_RECHECK_HOURS. From MACRO_OVERDUE_PERIODS periods (and 30 days) past its due
        date, such as a discontinued series, it waits for the revision check.
        """
        if checked is None or not (datetime.timedelta(0) <= now - checked
                                   < datetime.timedelta(days=MACRO_REVISION_RECHECK_DAYS)):
            return False
        if frequency == 'Daily':
            settled = (datetime.datetime.combine(last, datetime.time(), tzinfo=now.tzinfo)
                       + datetime.timedelta(hours=MACRO_SETTLE_HOURS))
            if checked < settled:
                return False
            due = pd.Timestamp(last) + pd.offsets.BDay(1)
            overdue = due + pd.offsets.BDay(MACRO_OVERDUE_PERIODS)
        else:
            step = MACRO_PERIODS[frequency]
            periods = 2 if frequency != 'Weekly' and last.day == 1 else 1
            due = pd.Timestamp(last) + step * periods
            overdue = due + step * MACRO_OVERDUE_PERIODS
        today = pd.Timestamp(now.date())
        if today < due or today >= max(overdue, due + pd.Timedelta(days=30)):
            return True
        return now - checked < datetime.timedelta(hours=MACRO_RECHECK_HOURS[frequency])

    def _macro_checks(self) -> Dict[str, datetime.datetime]:
        """When each series' source last answered, from MACRO_CHECKS_FILE (read once per run)."""
        path = MACRO_PROCESSED / MACRO_CHECKS_FILE
        cached = getattr(self, '_checks_cache', None)
        if cached is not None and cached[0] == path:
            return cached[1]
        checks = {}
        if path.exists():
            try:
                for key, stamp in json.loads(path.read_text(encoding='utf-8')).items():
                    moment = datetime.datetime.fromisoformat(stamp)
                    checks[key] = moment if moment.tzinfo else moment.replace(tzinfo=IST)
            except (OSError, ValueError, TypeError, AttributeError) as e:
                checks = {}
                print(f"  {MACRO_CHECKS_FILE} unreadable, so every macro series is checked: "
                      f"{type(e).__name__}: {e}", flush=True)
        self._checks_cache = (path, checks)
        return checks

    def _record_macro_check(self, *keys: str):
        """Stamps `keys` as checked now: their source answered, with or without new rows."""
        checks = self._macro_checks()
        now = datetime.datetime.now(IST)
        checks.update(dict.fromkeys(keys, now))
        path = MACRO_PROCESSED / MACRO_CHECKS_FILE
        temp = path.with_name(path.name + '.tmp')
        try:
            temp.write_text(json.dumps({key: stamp.isoformat(timespec='seconds')
                                        for key, stamp in sorted(checks.items())}, indent=1),
                            encoding='utf-8')
            os.replace(temp, path)
        except OSError as e:
            temp.unlink(missing_ok=True)
            print(f"  Check of {', '.join(keys)} not recorded, so the next run checks again: "
                  f"{type(e).__name__}: {e}", flush=True)

    def _macro_dates(self, symbol: str) -> Optional[pd.DataFrame]:
        """Date and Frequency of a stored Macro series: enough to judge freshness, at a
        fraction of _macro_read's cost. None when absent, unreadable or empty."""
        path = MACRO_PROCESSED / f"{symbol}.parquet"
        try:
            names = pq.read_schema(path).names
            frame = pd.read_parquet(path, engine='pyarrow',
                                    columns=[column for column in ('Date', 'Frequency') if column in names])
            dates = pd.to_datetime(frame['Date'], errors='coerce', utc=True).dt.tz_convert(None).dt.normalize()
        except Exception:
            return None
        frame = frame.assign(Date=dates.dt.date)[dates.notna()].sort_values('Date', kind='stable')
        return frame if not frame.empty else None

    def _macro_fresh(self, key: str, stored: Optional[pd.DataFrame], frequency: str = '') -> bool:
        """Whether series `key` can skip its download now (see _macro_is_fresh).

        `stored` needs Date (and Frequency, if any), as from _macro_dates. Never with --force,
        or without stored rows.
        """
        if self.force_refresh or stored is None or stored.empty:
            return False
        return self._macro_is_fresh(stored['Date'].max(), self._macro_frequency(stored, frequency),
                                    self._macro_checks().get(key), datetime.datetime.now(IST))

    @staticmethod
    def _print_fresh(symbols: List[str]):
        if symbols:
            print(f"  Still fresh, not downloaded ({len(symbols)}): {', '.join(symbols)}.", flush=True)

    @staticmethod
    def _macro_changes(stored: pd.DataFrame, combined: pd.DataFrame) -> tuple:
        """(new, revised, relabelled) rows of `combined` against `stored`, both normalized.

        New: dates `stored` lacks. Revised: a changed value, or a stored date dropped.
        Relabelled: the same value with other columns changed, e.g. Source RBI becoming BIS.
        """
        if stored.empty:
            return len(combined), 0, 0
        merged = stored.merge(combined, on='Date', how='outer', suffixes=('_stored', ''),
                              indicator=True)
        both = merged['_merge'].eq('both')
        same_value = merged['Value_stored'].eq(merged['Value'])
        labels = pd.concat([merged[f'{column}_stored'].ne(merged[column])
                            for column in MACRO_STRING_COLUMNS], axis=1).any(axis=1)
        return (int(merged['_merge'].eq('right_only').sum()),
                int(merged['_merge'].eq('left_only').sum() + (both & ~same_value).sum()),
                int((both & same_value & labels).sum()))

    @staticmethod
    def _macro_change_line(symbol: str, combined: pd.DataFrame, fetched: str) -> str:
        """The `[SYMBOL]` line for a written series: what changed against the stored rows, if anything."""
        new, revised, relabelled = combined.attrs.get('changes', (0, 0, 0))
        span = f"{len(combined):,} total ({combined['Date'].min()} to {combined['Date'].max()})"
        if not (new or revised or relabelled):
            return f"  [{symbol}] No change: {fetched} matched the stored rows; {span}."
        parts = [f"+{new:,} new" if new else '', f"{revised:,} revised" if revised else '',
                 f"{relabelled:,} relabelled" if relabelled else '']
        return f"  [{symbol}] {', '.join(part for part in parts if part)} ({fetched}) -> {span}."

    def _macro_write(self, symbol: str, new_df: pd.DataFrame,
                     existing: Optional[pd.DataFrame], replace: bool = False) -> pd.DataFrame:
        """Merges new rows into a stored Macro series and writes atomically, if anything changed.

        `replace` keeps only the new rows (a full-history refresh). attrs['changes'] of the
        returned frame holds _macro_changes against `existing`; when all are 0 the stored file
        is left as it is, so an unchanged series is not rewritten (or synced again).
        """
        stored = self._macro_normalize(existing)
        combined = self._macro_normalize(new_df)
        if not replace and not stored.empty:
            # New rows go last so drop_duplicates(keep='last') prefers them.
            combined = self._macro_normalize(pd.concat([stored, combined], ignore_index=True))
        if combined.empty:
            raise DownloadFailedError(f"No usable rows to write for {symbol}")

        for col in MACRO_STRING_COLUMNS:
            populated = combined.loc[combined[col] != '', col]
            if not populated.empty:
                combined.loc[combined[col] == '', col] = populated.iloc[-1]

        changes = self._macro_changes(stored, combined)
        if stored.empty or any(changes):
            target = MACRO_PROCESSED / f"{symbol}.parquet"
            temp_target = target.with_suffix('.parquet.tmp')
            try:
                combined.to_parquet(temp_target, engine='pyarrow', compression='zstd', index=False)
                temp_target.replace(target)
            except Exception:
                temp_target.unlink(missing_ok=True)
                raise
        combined.attrs['changes'] = changes
        return combined

    def download_japan_series(self, symbol: str, start_date: datetime.date) -> Optional[pd.DataFrame]:
        """Fetch an exact Japan indicator without silently substituting a proxy."""
        definition = japan_macro.JAPAN_SERIES[symbol]
        provider = definition['provider']
        if provider == 'FRED':
            return self.download_fred_series(
                symbol, definition['series'], definition['name'], definition['unit'], start_date)
        if provider == 'Yahoo':
            return self.download_yahoo_series(
                symbol, definition['series'], definition['name'], definition['unit'], start_date)
        if provider == 'Derived':
            inputs = []
            for dependency, expected_unit in [('FEDTARU', 'Percent'), ('JPPOLRATE', 'Percent'),
                                               ('JPJPYIV', 'Percent annualized')]:
                frame = self._macro_read(dependency)
                if frame is None:
                    return None
                if not frame['Unit'].eq(expected_unit).all():
                    raise DownloadFailedError(f'Unexpected units for {dependency}: expected {expected_unit}')
                inputs.append(frame)
            return japan_macro.calculate_carry_to_risk(*inputs)
        if provider is None:
            return None

        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            try:
                if provider == 'BIS':
                    return japan_macro.download_bis_series(definition, start_date)
                if provider == 'CFTC':
                    return japan_macro.download_cftc_jpy(start_date)
                if provider == 'ESRI':
                    return japan_macro.download_esri_leading()
                if provider == 'MOF':
                    return japan_macro.download_mof_current_account()
                if provider == 'Dashboard':
                    return japan_macro.download_dashboard_series(definition, start_date)
                raise ValueError(f'Unsupported Japan source: {provider}')
            except (requests.exceptions.RequestException, ValueError, KeyError, zipfile.BadZipFile) as error:
                last_error = error
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    delay = float(2 ** attempt)
                    response = getattr(error, 'response', None)
                    if response is not None and response.status_code == 429:
                        try:
                            delay = max(delay, float(response.headers.get('Retry-After', 0)))
                        except (TypeError, ValueError):
                            pass
                    print(f"  [{symbol}] {provider} attempt {attempt + 1}/"
                          f"{self.MACRO_MAX_RETRIES} failed: {error}. Retrying in {delay:.0f}s.",
                          flush=True)
                    time.sleep(delay)
        raise DownloadFailedError(f'Japan download failed for {symbol}: {last_error}')

    def update_japan_series(self):
        """Refresh the stale Japan series with common metadata and isolated failures."""
        print('\n--- Japan Macro and Carry Trade ---', flush=True)
        fresh = []
        for symbol, definition in japan_macro.JAPAN_SERIES.items():
            if definition['provider'] is None:
                print(f"  [{symbol}] Unavailable: {definition['unavailable']}", flush=True)
                continue
            try:
                derived = definition['provider'] == 'Derived'
                if not derived and self._macro_fresh(symbol, self._macro_dates(symbol), definition['frequency']):
                    fresh.append(symbol)
                    continue
                existing = self._macro_read(symbol)
                overlap = definition.get(
                    'overlap_days', MACRO_REFRESH_OVERLAP_DAYS
                    if definition['provider'] == 'Yahoo' else FRED_REVISION_OVERLAP_DAYS)
                start = self._macro_incremental_start(existing, overlap)
                full = start is None or definition.get('full_refresh') or derived
                if full:
                    start = (pd.Timestamp(datetime.date.today())
                             - pd.DateOffset(years=MACRO_MAX_HISTORY_YEARS)).date()
                frame = self.download_japan_series(symbol, start)
                if frame is None or frame.empty:
                    if not derived:
                        self._record_macro_check(symbol)
                    reason = definition.get('unavailable', f'No new data since {start}.')
                    print(f'  [{symbol}] {reason}', flush=True)
                    continue
                frame = frame.copy()
                frame['Symbol'] = symbol
                for column in ['Series', 'Name', 'Unit', 'Source', 'Frequency', 'Description']:
                    frame[column] = definition[column.lower()]
                frame = self._macro_normalize(frame)
                frame = frame[(frame['Date'] >= start) & np.isfinite(frame['Value'])]
                if frame.empty:
                    if not derived:
                        self._record_macro_check(symbol)
                    print(f'  [{symbol}] No usable observations since {start}.', flush=True)
                    continue
                combined = self._macro_write(symbol, frame, existing)
                if not derived:
                    self._record_macro_check(symbol)
                scope = 'computed' if derived else 'fetched' if full else f'fetched from {start}'
                print(self._macro_change_line(symbol, combined, f"{len(frame):,} rows {scope}"),
                      flush=True)
            except Exception as error:
                print(f'  [{symbol}] Update failed; stored data retained: '
                      f'{type(error).__name__}: {error}', flush=True)
        self._print_fresh(fresh)

    def _write_valuation_series(self, symbol, definition, frame, existing, scope='fetched'):
        """Apply the shared schema and atomic write to a market-specific valuation."""
        if frame is None or frame.empty:
            print(f"  [{symbol}] {definition.get('unavailable', 'No usable source observations.')}", flush=True)
            return existing
        frame = frame.copy()
        frame['Symbol'] = symbol
        for column in ['Series', 'Name', 'Unit', 'Source', 'Frequency', 'Description']:
            frame[column] = definition[column.lower()]
        if 'Estimated' in frame:
            frame.loc[frame['Estimated'].eq(True), 'Description'] += ' Source marks this observation as estimated.'
        frame = self._macro_normalize(frame)
        frame = frame[np.isfinite(frame['Value']) & (frame['Date'] <= datetime.date.today())]
        if frame.empty:
            raise DownloadFailedError(f'No finite historical observations for {symbol}')
        replace = bool(definition.get('full_refresh'))
        if replace and existing is not None and not existing.empty:
            if (frame['Date'].min() > existing['Date'].min()
                    or frame['Date'].max() < existing['Date'].max()):
                raise DownloadFailedError(f'Truncated full-history response for {symbol}; stored history retained')
        combined = self._macro_write(symbol, frame, existing, replace=replace)
        print(self._macro_change_line(symbol, combined, f"{len(frame):,} rows {scope}"), flush=True)
        return combined

    def download_schiller_series(self, symbol, start_date, workbook_cache=None):
        """Fetch US-only valuations, retrying HTTP and parser failures together."""
        definition = schiller_macro.SCHILLER_SERIES[symbol]
        if definition['provider'] is None:
            return None
        cache = workbook_cache if workbook_cache is not None else {}
        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            try:
                if definition['provider'] == 'Shiller':
                    if 'shiller' not in cache:
                        cache['shiller'] = schiller_macro.download_shiller_workbook()
                    frame = cache['shiller'][symbol].copy()
                elif definition['provider'] == 'Multpl':
                    frame = schiller_macro.download_multpl_series(definition)
                else:
                    raise ValueError('Unsupported US valuation provider')
                dates = pd.to_datetime(frame['Date'], errors='raise').dt.date
                return frame[dates >= start_date].copy()
            except Exception as error:
                last_error = error
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    delay = float(2 ** attempt)
                    response = getattr(error, 'response', None)
                    if response is not None and response.status_code == 429:
                        try:
                            delay = max(delay, float(response.headers.get('Retry-After', 0)))
                        except (TypeError, ValueError):
                            pass
                    print(f'  [{symbol}] Attempt {attempt + 1}/{self.MACRO_MAX_RETRIES} '
                          f'failed: {error}. Retrying in {delay:.0f}s.', flush=True)
                    time.sleep(delay)
        raise DownloadFailedError(f'US Schiller download failed for {symbol}: {last_error}')

    def update_schiller_series(self):
        """Refresh the stale US series without clipping nineteenth-century source history.

        schiller_macro.SKIPPED_SERIES (sources that fail) are not requested. The three Shiller
        workbook series share one download, so a stale one refreshes all three.
        """
        print('\n--- US Schiller Valuation ---', flush=True)
        series = {symbol: definition for symbol, definition in schiller_macro.SCHILLER_SERIES.items()
                  if symbol not in schiller_macro.SKIPPED_SERIES}
        stale = {symbol for symbol, definition in series.items()
                 if not self._macro_fresh(symbol, self._macro_dates(symbol), definition['frequency'])}
        workbook_stale = any(definition['provider'] == 'Shiller' and symbol in stale
                             for symbol, definition in series.items())
        workbook_cache = {}
        workbook_failed = False
        fresh = []
        for symbol, definition in series.items():
            if definition['provider'] is None:
                print(f"  [{symbol}] Unavailable: {definition['unavailable']}", flush=True)
                continue
            if definition['provider'] == 'Shiller' and workbook_failed:
                print(f'  [{symbol}] Workbook unavailable; stored history retained.', flush=True)
                continue
            if not (workbook_stale if definition['provider'] == 'Shiller' else symbol in stale):
                fresh.append(symbol)
                continue
            try:
                existing = self._macro_read(symbol)
                start = self._macro_incremental_start(existing, FRED_REVISION_OVERLAP_DAYS)
                if start is None or definition.get('full_refresh'):
                    start = datetime.date(1871, 1, 1)
                frame = self.download_schiller_series(symbol, start, workbook_cache)
                self._write_valuation_series(symbol, definition, frame, existing)
                self._record_macro_check(symbol)
            except Exception as error:
                if definition['provider'] == 'Shiller' and 'shiller' not in workbook_cache:
                    workbook_failed = True
                print(f'  [{symbol}] Update failed; stored data retained: '
                      f'{type(error).__name__}: {error}', flush=True)
        self._print_fresh(fresh)
        skipped = [symbol for symbol in schiller_macro.SCHILLER_SERIES if symbol in schiller_macro.SKIPPED_SERIES]
        if skipped:
            print(f"  Skipped, source broken (schiller_macro.SKIPPED_SERIES): {', '.join(skipped)}.",
                  flush=True)

    def update_india_schiller_series(self):
        """Update Indian-only valuation outputs; never use US inputs or substitutes.

        INCPI is downloaded only when stale (the FRED step may just have checked it); the
        valuations are recomputed from stored NSE history and rewritten only when they change.
        """
        print('\n--- India Schiller / NIFTY Valuation ---', flush=True)
        for symbol, definition in nifty_macro.NIFTY_SERIES.items():
            if definition['provider'] is None:
                print(f"  [{symbol}] Unavailable: {definition['unavailable']}", flush=True)
        cpi_symbol = nifty_macro.INDIA_CPI_SYMBOL
        cpi = self._macro_read(cpi_symbol)
        definition = nifty_macro.NIFTY_SERIES[cpi_symbol]
        if self._macro_fresh(cpi_symbol, cpi, definition['frequency']):
            self._print_fresh([cpi_symbol])
        else:
            try:
                start = self._macro_incremental_start(cpi, FRED_REVISION_OVERLAP_DAYS)
                if start is None:
                    start = datetime.date(1960, 1, 1)
                fresh = self.download_fred_series(
                    cpi_symbol, nifty_macro.INDIA_CPI_SERIES, definition['name'],
                    nifty_macro.INDIA_CPI_UNIT, start)
                if fresh is not None and not fresh.empty:
                    nifty_macro.validate_india_cpi(fresh)
                cpi = self._write_valuation_series(cpi_symbol, definition, fresh, cpi,
                                                   f'fetched from {start}')
                self._record_macro_check(cpi_symbol)
            except Exception as error:
                print(f'  [{cpi_symbol}] Refresh failed; using stored Indian CPI only: {error}', flush=True)
        index_path = INDICES_PROCESSED / 'NIFTY.parquet'
        if not index_path.exists():
            print('  [NIFTY] No stored NSE NIFTY index history. Valuation outputs unavailable.', flush=True)
            return
        try:
            index_frame = pd.read_parquet(index_path, engine='pyarrow')
            monthly = nifty_macro.nifty_monthly_valuation(index_frame)
            metrics = nifty_macro.calculate_nifty_metrics(monthly)
        except Exception as error:
            print(f'  [NIFTY] Invalid Indian index history; existing valuations retained: {error}', flush=True)
            return
        try:
            metrics['NIFTYCAPE'] = nifty_macro.calculate_nifty_cape(monthly, cpi)
        except Exception as error:
            print(f'  [NIFTYCAPE] Calculation rejected; stored data retained: {error}', flush=True)
        for symbol, definition in nifty_macro.NIFTY_SERIES.items():
            if definition['provider'] not in ('Stored NSE', 'Derived'):
                continue
            try:
                self._write_valuation_series(
                    symbol, definition, metrics.get(symbol), self._macro_read(symbol),
                    'computed from stored NIFTY history')
            except Exception as error:
                print(f'  [{symbol}] Update failed; stored data retained: {error}', flush=True)

    def update_fred_series(self):
        """Refreshes the stale series in FRED_SERIES (see _macro_is_fresh)."""
        if not FRED_SERIES:
            return

        print("\n--- FRED Macro Series ---", flush=True)
        fresh = []
        for symbol, series_id, name, unit in FRED_SERIES:
            try:
                if self._macro_fresh(symbol, self._macro_dates(symbol),
                                     FRED_SERIES_METADATA.get(series_id, ('',))[0]):
                    fresh.append(symbol)
                    continue
                existing = self._macro_read(symbol)
                overlap_days = (
                    FRED_REVISION_OVERLAP_DAYS
                    if series_id in FRED_SERIES_METADATA
                    else MACRO_REFRESH_OVERLAP_DAYS
                )
                start = self._macro_incremental_start(existing, overlap_days)
                if start is None:
                    start = (pd.Timestamp(datetime.date.today())
                             - pd.DateOffset(years=MACRO_MAX_HISTORY_YEARS)).date()

                df = self.download_fred_series(symbol, series_id, name, unit, start)
                if df is None or df.empty:
                    self._record_macro_check(symbol)
                    print(f"  [{symbol}] No new data since {start}.", flush=True)
                    continue

                combined = self._macro_write(symbol, df, existing)
                self._record_macro_check(symbol)
                print(self._macro_change_line(symbol, combined, f"{len(df):,} rows fetched from {start}"),
                      flush=True)
            except Exception as e:
                print(f"  [{symbol}] Update failed: {type(e).__name__}: {e}", flush=True)
        self._print_fresh(fresh)

    def update_worldbank_series(self):
        """Refreshes the stale series in WORLDBANK_SERIES (see _macro_is_fresh)."""
        if not WORLDBANK_SERIES:
            return

        print("\n--- World Bank Macro Series ---", flush=True)
        fresh = []
        for symbol, indicator, country, name, unit in WORLDBANK_SERIES:
            try:
                if self._macro_fresh(symbol, self._macro_dates(symbol),
                                     WORLDBANK_SERIES_METADATA.get(indicator, ('',))[0]):
                    fresh.append(symbol)
                    continue
                existing = self._macro_read(symbol)
                start = self._macro_incremental_start(
                    existing, WORLDBANK_REVISION_OVERLAP_DAYS)
                if start is None:
                    start = (pd.Timestamp(datetime.date.today())
                             - pd.DateOffset(years=MACRO_MAX_HISTORY_YEARS)).date()

                df = self.download_worldbank_series(
                    symbol, indicator, country, name, unit, start)
                if df is None or df.empty:
                    self._record_macro_check(symbol)
                    print(f"  [{symbol}] No new data since {start}.", flush=True)
                    continue

                combined = self._macro_write(symbol, df, existing)
                self._record_macro_check(symbol)
                print(self._macro_change_line(symbol, combined, f"{len(df):,} rows fetched from {start}"),
                      flush=True)
            except Exception as e:
                print(f"  [{symbol}] Update failed: {type(e).__name__}: {e}", flush=True)
        self._print_fresh(fresh)

    def update_yahoo_series(self):
        """Refreshes the stale series in YAHOO_SERIES (see _macro_is_fresh).

        A bar dated on a day still trading is fetched again on every run until it settles.
        """
        if not YAHOO_SERIES:
            return
        print("\n--- Yahoo Finance Series ---", flush=True)
        fresh = []
        for symbol, ticker, name, unit in YAHOO_SERIES:
            try:
                if self._macro_fresh(symbol, self._macro_dates(symbol), 'Daily'):
                    fresh.append(symbol)
                    continue
                existing = self._macro_read(symbol)
                start = self._macro_incremental_start(existing)

                df = self.download_yahoo_series(symbol, ticker, name, unit, start)
                if df is None or df.empty:
                    self._record_macro_check(symbol)
                    print(f"  [{symbol}] No new data for {ticker}.", flush=True)
                    continue

                combined = self._macro_write(symbol, df, existing)
                self._record_macro_check(symbol)
                scope = f"from {start}" if start else "(full history)"
                print(self._macro_change_line(symbol, combined, f"{len(df):,} rows fetched {scope}"),
                      flush=True)
            except Exception as e:
                print(f"  [{symbol}] Update failed: {type(e).__name__}: {e}", flush=True)
        self._print_fresh(fresh)

    def _ratio_input(self, symbol: str) -> Optional[pd.DataFrame]:
        """A ratio input: the stored Macro series, else the Close of an NSE index file."""
        stored = self._macro_read(symbol)
        if stored is not None:
            return stored
        path = INDICES_PROCESSED / f"{symbol}.parquet"
        if not path.exists():
            return None
        index = pd.read_parquet(path, engine='pyarrow', columns=['Date', 'Close'])
        normalized = self._macro_normalize(
            index.rename(columns={'Close': 'Value'}).assign(Frequency='Daily'))
        return normalized if not normalized.empty else None

    def update_macro_ratios(self, ratios=None, label: str = "Derived Macro Ratios"):
        """Incrementally recomputes ratios of stored series (MACRO_RATIOS by default).

        Inputs come from Macro/Processed, or from the Close of an NSE index file when
        Macro has no such symbol (SECTOR_RATIOS).
        """
        ratios = MACRO_RATIOS if ratios is None else ratios
        if not ratios:
            return

        print(f"\n--- {label} ---", flush=True)
        for symbol, num_symbol, den_symbol, name in ratios:
            try:
                numerator = self._ratio_input(num_symbol)
                denominator = self._ratio_input(den_symbol)
                if numerator is None or numerator.empty or denominator is None or denominator.empty:
                    print(f"  [{symbol}] Skipped - {num_symbol} or {den_symbol} "
                          f"not available.", flush=True)
                    continue

                existing = self._macro_read(symbol)
                start = self._macro_incremental_start(existing)

                merged = pd.merge(
                    numerator[['Date', 'Value']].rename(columns={'Value': 'Numerator'}),
                    denominator[['Date', 'Value']].rename(columns={'Value': 'Denominator'}),
                    on='Date', how='inner')
                if start is not None:
                    merged = merged[merged['Date'] >= start]
                merged = merged[merged['Denominator'].notna() & (merged['Denominator'] != 0)]
                if merged.empty:
                    print(f"  [{symbol}] No new dates to compute.", flush=True)
                    continue

                df = pd.DataFrame({
                    'Date': merged['Date'].to_numpy(),
                    'Symbol': symbol,
                    'Value': (merged['Numerator'] / merged['Denominator']).to_numpy(),
                    'Series': f"{num_symbol}/{den_symbol}",
                    'Name': name,
                    'Unit': 'Ratio',
                    'Source': 'Derived',
                    'Frequency': numerator['Frequency'].iloc[-1],
                    'Description': f"Ratio of {num_symbol} to {den_symbol}, "
                                   f"computed on their common dates.",
                })[MACRO_COLUMNS]

                combined = self._macro_write(symbol, df, existing)
                scope = f"from {start}" if start is not None else "(full history)"
                print(self._macro_change_line(symbol, combined, f"{len(df):,} rows computed {scope}"),
                      flush=True)
            except Exception as e:
                print(f"  [{symbol}] Update failed: {type(e).__name__}: {e}", flush=True)

    # --- Market-regime pillar sources (README "Market-Regime Pillars") ---

    def update_market_regime_pillars(self):
        """Refreshes the pillar sources that are neither FRED/Yahoo series nor per-day NSE reports.

        FRED_SERIES and YAHOO_SERIES hold the pillars' FRED and Yahoo series. Participant
        OI and GIFT Nifty history are per-day categories in run_incremental_update, which
        also computes breadth and sector ratios after the NSE downloads. A step that fails
        unexpectedly is reported and skipped, so it never stops the NSE downloads.
        """
        for step in (self.update_fii_dii_activity,   # Pillar 1
                     self.update_fbil_series,        # Pillar 2
                     self.update_bis_series,         # Pillar 2
                     self.update_ccil_10y,           # Pillar 2
                     self.update_gift_nifty_quote,   # Pillar 3
                     self.update_nse_holidays,       # Pillar 6
                     self.update_macro_events):      # Pillar 6
            try:
                step()
            except Exception as e:
                print(f"  {step.__name__} failed; stored data kept: {type(e).__name__}: {e}",
                      flush=True)

    def _write_latest_rows(self, frame: pd.DataFrame):
        """Stores each symbol of a latest-day Macro frame, keeping each symbol's history.

        These sources cannot resend history, so a stored file that cannot be read is
        left alone rather than replaced by the latest rows.
        """
        for symbol, rows in frame.groupby('Symbol', sort=False):
            try:
                combined = self._macro_write(symbol, rows, self._macro_read_strict(symbol))
                latest = rows.iloc[-1]
                change = '' if any(combined.attrs['changes']) else ', unchanged'
                print(f"  [{symbol}] {pd.Timestamp(latest['Date']):%Y-%m-%d}: "
                      f"{latest['Value']:,.4f} {latest['Unit']}{change} -> {len(combined):,} days stored "
                      f"(from {combined['Date'].min()}).", flush=True)
            except Exception as e:
                print(f"  [{symbol}] Update failed; stored data retained: "
                      f"{type(e).__name__}: {e}", flush=True)

    def _dalalos_get(self, params: Dict[str, str], key: str) -> tuple:
        """One DalalOS FII/DII page: (response envelope, credits charged).

        429 and server or network failures are retried with backoff. Any other refusal
        (401 key, 402 monthly credits used up, 403 plan) raises at once: retrying cannot help.
        """
        headers = {'Authorization': f'Bearer {key}', 'Accept': 'application/json'}
        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            retry_delay = float(2 ** attempt)
            try:
                response = requests.get(DALALOS_FIIDII_URL, params=params, headers=headers,
                                        timeout=30 + attempt * 15)
            except requests.exceptions.RequestException as e:
                last_error = f"{type(e).__name__}: {e}"
                if key:
                    last_error = last_error.replace(key, '<key>')
            else:
                try:
                    body = response.json()
                except ValueError:
                    body = None
                if (response.status_code == 200 and isinstance(body, dict)
                        and body.get('status') == 'success'):
                    charged = str(response.headers.get('X-DalalOS-Credits-Charged', '0')).strip()
                    return body, int(charged) if charged.isdigit() else 0
                if isinstance(body, dict):
                    last_error = (f"HTTP {response.status_code} {body.get('reason_code')}: "
                                  f"{body.get('error')}")
                    if response.status_code != 429 and response.status_code < 500:
                        raise DownloadFailedError(f"DalalOS refused the call ({last_error})")
                else:
                    last_error = f"HTTP {response.status_code}, not JSON: {response.text[:120]!r}"
                if response.status_code == 429:
                    try:
                        retry_delay = max(retry_delay, float(response.headers.get('Retry-After', 0)))
                    except (TypeError, ValueError):
                        pass
            if attempt < self.MACRO_MAX_RETRIES - 1:
                print(f"  DalalOS attempt {attempt + 1}/{self.MACRO_MAX_RETRIES} failed: "
                      f"{last_error}. Retrying in {retry_delay:.0f}s.", flush=True)
                time.sleep(retry_delay)
        raise DownloadFailedError(
            f"DalalOS call failed after {self.MACRO_MAX_RETRIES} attempts: {last_error}")

    def download_fii_dii_window(self, start: datetime.date, end: datetime.date,
                                key: str) -> tuple:
        """DalalOS's FII/DII rows for start..end, at most FIIDII_WINDOW_DAYS: (rows, credits).

        A long answer comes in pages linked by next_cursor; later pages cost no credit.
        """
        params = {'from': start.isoformat(), 'to': end.isoformat(), 'segment': 'cash'}
        rows, credits, cursors = [], 0, set()
        while True:
            body, charged = self._dalalos_get(params, key)
            credits += charged
            data = body.get('data') or {}
            results = (data.get('results') or []) if isinstance(data, dict) else None
            if not isinstance(results, list):
                raise DownloadFailedError(f"Unexpected DalalOS FII/DII answer: {str(data)[:160]}")
            rows.extend(results)
            cursor = data.get('next_cursor')
            if data.get('has_more') and cursor and cursor not in cursors:
                cursors.add(cursor)
                params['cursor'] = cursor
                continue
            if data.get('has_more') or data.get('truncated'):
                raise DownloadFailedError(f"DalalOS cut its {start} to {end} answer short")
            return rows, credits

    @staticmethod
    def _parse_fii_dii(results: List[dict]) -> pd.DataFrame:
        """Macro rows FIIBUY/FIISELL/FIINET and DIIBUY/DIISELL/DIINET (Rs crore) from DalalOS rows.

        Blank DII values (every day before 16 April 2007) are left out. A participant's day
        with a missing value, or a net that is not buy minus sell, is reported and left out,
        so one bad day never blocks the rest. Rows without the expected fields, or with no
        readable FII day, mean the answer changed shape and raise.
        """
        fields = ['trade_date'] + [f"{participant}_{measure}" for participant in ('fii', 'dii')
                                   for measure in ('buy', 'sell', 'net')]
        rows, skipped = [], []
        for item in results:
            if not isinstance(item, dict) or any(field not in item for field in fields):
                raise DownloadFailedError(f"Unexpected DalalOS FII/DII row: {str(item)[:160]}")
            date = pd.to_datetime(str(item['trade_date']), format='%Y-%m-%d', errors='coerce')
            if pd.isna(date):
                skipped.append(f"{item['trade_date']!r}: unreadable date")
                continue
            upstream = str(item.get('source') or '').strip()
            source = (f"DalalOS ({FIIDII_UPSTREAMS.get(upstream.lower(), upstream)})"
                      if upstream else 'DalalOS')
            for participant, label in (('FII', 'FII/FPI'), ('DII', 'DII')):
                raw = [item[f"{participant.lower()}_{measure}"] for measure in ('buy', 'sell', 'net')]
                if all(value is None for value in raw):
                    continue
                buy, sell, net = pd.to_numeric(pd.Series(raw, dtype=object), errors='coerce')
                if pd.isna(buy) or pd.isna(sell) or pd.isna(net):
                    skipped.append(f"{date:%Y-%m-%d} {participant}: incomplete values {raw}")
                    continue
                if abs(buy - sell - net) > 0.05:
                    skipped.append(f"{date:%Y-%m-%d} {participant}: net {net:,.2f} is not "
                                   f"buy {buy:,.2f} minus sell {sell:,.2f}")
                    continue
                for suffix, value, measure in zip(('BUY', 'SELL', 'NET'), (buy, sell, net),
                                                   ('Gross Purchases', 'Gross Sales', 'Net Purchases')):
                    rows.append({'Date': date, 'Symbol': f"{participant}{suffix}", 'Value': float(value),
                                 'Series': f"DalalOS market-fii-dii-flow "
                                           f"{participant.lower()}_{suffix.lower()}",
                                 'Name': f"{label} Cash Market {measure}", 'Unit': 'INR crore',
                                 'Source': source, 'Frequency': 'Daily',
                                 'Description': FIIDII_DESCRIPTION})
        for note in skipped[:5]:
            print(f"    Left out {note}.", flush=True)
        if len(skipped) > 5:
            print(f"    ...and {len(skipped) - 5} more days left out.", flush=True)
        frame = pd.DataFrame(rows, columns=MACRO_COLUMNS)
        if results and not frame['Symbol'].str.startswith('FII').any():
            raise DownloadFailedError(f"No readable FII day in DalalOS's {len(results)} rows")
        return frame

    @staticmethod
    def _fii_dii_due_day(now: datetime.datetime, holidays=frozenset()) -> datetime.date:
        """Newest trading day DalalOS should hold at `now` (IST): today from FIIDII_RELEASE_TIME.

        Weekends and `holidays` (NSE capital-market holidays) are not trading days. A closure
        missing from `holidays` still makes a call that finds nothing new.
        """
        due = now.date() if now.time() >= FIIDII_RELEASE_TIME else now.date() - datetime.timedelta(days=1)
        while due.weekday() >= 5 or due in holidays:
            due -= datetime.timedelta(days=1)
        return due

    def _stored_cm_holidays(self) -> frozenset:
        """NSE capital-market holidays the Pillar 6 step stored; none when missing or unreadable."""
        path = CALENDAR_PROCESSED / NSE_HOLIDAYS_FILE
        if not path.exists():
            return frozenset()
        try:
            frame = self._restore_date_columns(pd.read_parquet(path, engine='pyarrow'))
            return frozenset(frame.loc[frame['Symbol'].eq('CM'), 'Date'])
        except Exception as e:
            print(f"  NSE holiday calendar unreadable, so only weekends are skipped: "
                  f"{type(e).__name__}: {e}", flush=True)
            return frozenset()

    @classmethod
    def _fii_dii_windows(cls, stored: Dict[str, Optional[pd.DataFrame]],
                         now: datetime.datetime, holidays=frozenset()) -> List[tuple]:
        """(from, to) DalalOS windows still to fetch, in the order to fetch them.

        FII rows exist on every DalalOS day and the FII files are written last, so the newest
        day every FII file holds is held by all six. Windows grow the stored days outwards:
        newer days oldest first, then older days newest first, so a run that stops early
        leaves no gap. A file starting after DalalOS's first day for it (FIIDII_HISTORY_START,
        or FIIDII_DII_START for DII) keeps older windows coming, so an interrupted rebuild of
        any one file resumes. With nothing stored in a file, everything is fetched, newest first.
        No window is due while the newest trading day (see _fii_dii_due_day) is stored.
        """
        one_day = datetime.timedelta(days=1)
        span = datetime.timedelta(days=FIIDII_WINDOW_DAYS - 1)

        def newest_first(start, end):
            windows = []
            while end >= start:
                windows.append((max(start, end - span), end))
                end = windows[-1][0] - one_day
            return windows

        today, ends, gaps = now.date(), [], []
        for symbol in FIIDII_SYMBOLS:
            frame = stored.get(symbol)
            dates = (frame.loc[frame['Source'].str.startswith('DalalOS'), 'Date']
                     if frame is not None else pd.Series(dtype=object))
            if dates.empty:
                return newest_first(FIIDII_HISTORY_START, today)
            begins = FIIDII_HISTORY_START
            if symbol.startswith('DII'):
                begins = max(begins, FIIDII_DII_START)
            if dates.min() > begins + FIIDII_START_SLACK:
                gaps.append((begins, dates.min()))
            if symbol.startswith('FII'):
                ends.append(dates.max())
        last, windows = min(ends), []
        older_end = max((first for _, first in gaps), default=today) - one_day
        if last < cls._fii_dii_due_day(now, holidays):
            start = last - datetime.timedelta(days=MACRO_REFRESH_OVERLAP_DAYS)
            older_end = min(older_end, start - one_day)
            while start <= today:
                windows.append((start, min(start + span, today)))
                start = windows[-1][1] + one_day
        if gaps:
            windows += newest_first(min(begins for begins, _ in gaps), older_end)
        return windows

    def update_fii_dii_activity(self):
        """Pillar 1: daily FII/DII cash-market activity from DalalOS, back to FIIDII_HISTORY_START.

        Every call costs a DalalOS credit (50 a month on the free plan), even one that finds no
        rows: the first run takes about 21, later runs one, or none while the newest trading day
        is stored. Weekends and the NSE capital-market holidays in the stored Pillar 6 calendar
        are not trading days, so they never cost a call. When a call finds no figures for the
        newest trading day yet, the next waits FIIDII_RETRY_HOURS (--force asks at once). Each
        window is stored as it arrives, so a run stopped by the monthly limit or an error keeps
        what it got, and the next run carries on from there.
        """
        print("\n--- Pillar 1: FII/DII Cash Market Activity (DalalOS, daily from April 2006) ---",
              flush=True)
        key = os.environ.get(DALALOS_KEY_ENV, '').strip()
        if not re.fullmatch(r'[\x21-\x7e]+', key):
            print(f"  Not updated: set {DALALOS_KEY_ENV} to your free DalalOS API key from "
                  f"{DALALOS_KEYS_PAGE}, on one line without spaces.", flush=True)
            return
        stored = {}
        for symbol in FIIDII_SYMBOLS:
            try:
                stored[symbol] = self._macro_read_strict(symbol)
            except Exception as e:
                print(f"  [{symbol}] Stored file unreadable, so nothing was updated. Deleting it "
                      f"makes the next run download the whole history again (about 21 credits): "
                      f"{type(e).__name__}: {e}", flush=True)
                return
        now, holidays = datetime.datetime.now(IST), self._stored_cm_holidays()
        windows = self._fii_dii_windows(stored, now, holidays)
        if not windows:
            print(f"  Up to date through {stored['FIINET']['Date'].max()}: no DalalOS call made "
                  f"(0 credits). The next trading day's figures are fetched from "
                  f"{FIIDII_RELEASE_TIME:%H:%M} IST that day; weekends and stored NSE holidays "
                  f"are skipped.", flush=True)
            return
        # A window ending today asks for the newest trading day. Unless a file is being rebuilt,
        # a call made after that day's release that left windows due found none of its figures.
        due = self._fii_dii_due_day(now, holidays)
        asked = None if self.force_refresh else self._macro_checks().get('FIIDII')
        refreshing = windows[0][1] == now.date() and all(
            frame is not None and frame['Source'].str.startswith('DalalOS').any()
            for frame in stored.values())
        if (refreshing and asked is not None
                and asked >= datetime.datetime.combine(due, FIIDII_RELEASE_TIME, tzinfo=IST)
                and now - asked < datetime.timedelta(hours=FIIDII_RETRY_HOURS)):
            retry = asked + datetime.timedelta(hours=FIIDII_RETRY_HOURS)
            print(f"  DalalOS had no figures for {due} when asked at {asked:%Y-%m-%d %H:%M} IST: "
                  f"no call before {retry:%H:%M} IST (0 credits; --force asks now).", flush=True)
            return
        credits = 0
        try:
            for start, end in windows:
                results, charged = self.download_fii_dii_window(start, end, key)
                self._record_macro_check('FIIDII')
                credits += charged
                days = len({str(row.get('trade_date')) for row in results if isinstance(row, dict)})
                print(f"  {start} to {end}: {days:,} days, "
                      f"{charged} credit{'' if charged == 1 else 's'}.", flush=True)
                frame = self._parse_fii_dii(results)
                for symbol in FIIDII_SYMBOLS:
                    rows = frame[frame['Symbol'] == symbol]
                    if not rows.empty:
                        stored[symbol] = self._macro_write(symbol, rows, stored[symbol])
        except Exception as e:
            print(f"  Stopped; what was fetched is stored and the next run carries on: "
                  f"{type(e).__name__}: {e}", flush=True)
        for symbol in FIIDII_SYMBOLS:
            frame = stored[symbol]
            if frame is not None:
                print(f"  [{symbol}] {len(frame):,} days stored ({frame['Date'].min()} to "
                      f"{frame['Date'].max()}).", flush=True)
        print(f"  DalalOS credits used: {credits}.", flush=True)

    def update_fbil_series(self):
        """Pillar 2: refreshes the stale FBIL_SERIES, one request series per FBIL product."""
        if not FBIL_SERIES:
            return
        print("\n--- Pillar 2: FBIL Benchmarks (USD/INR Reference Rate, MIBOR, T-Bills) ---", flush=True)
        fresh = []
        for product in dict.fromkeys(entry[1] for entry in FBIL_SERIES):
            entries = [entry for entry in FBIL_SERIES if entry[1] == product]
            if all(self._macro_fresh(entry[0], self._macro_dates(entry[0]), 'Daily') for entry in entries):
                fresh.extend(entry[0] for entry in entries)
                continue
            existing = {entry[0]: self._macro_read(entry[0]) for entry in entries}
            starts = [self._macro_incremental_start(existing[entry[0]]) for entry in entries]
            start = FBIL_HISTORY_START if None in starts else min(starts)
            try:
                rows = self.download_fbil_product(product, start)
            except Exception as e:
                print(f"  [FBIL {product}] Update failed; stored data retained: "
                      f"{type(e).__name__}: {e}", flush=True)
                continue
            for symbol, _, field, value, name, unit in entries:
                try:
                    frame = self._fbil_frame(rows, symbol, product, field, value, name, unit)
                    if frame.empty:
                        self._record_macro_check(symbol)
                        print(f"  [{symbol}] No FBIL data since {start}.", flush=True)
                        continue
                    combined = self._macro_write(symbol, frame, existing[symbol])
                    self._record_macro_check(symbol)
                    print(self._macro_change_line(symbol, combined, f"{len(frame):,} rows fetched from {start}"),
                          flush=True)
                except Exception as e:
                    print(f"  [{symbol}] Update failed: {type(e).__name__}: {e}", flush=True)
        self._print_fresh(fresh)

    def update_bis_series(self):
        """Pillar 2: refreshes BIS_SERIES, then stores the run date's rate from RBI's home page.

        BIS publishes weeks late, so a day RBI stamps (Source RBI) is replaced once BIS
        covers it. The BIS refresh restarts from BIS's own latest row, never from an RBI
        stamp, so the days between the two are still filled. BIS is asked only while its
        rows are stale (see _macro_is_fresh); RBI's page on every run, as a rate announced
        later that day must replace an earlier stamp.
        """
        if not BIS_SERIES:
            return
        print("\n--- Pillar 2: Policy Repo Rate (BIS, RBI home page) ---", flush=True)
        for definition in BIS_SERIES:
            symbol = definition['symbol']
            try:
                existing = self._macro_read_strict(symbol)
            except Exception as e:
                print(f"  [{symbol}] Stored file unreadable; kept as it is, not updated: "
                      f"{type(e).__name__}: {e}", flush=True)
                continue
            try:
                from_bis = existing[existing['Source'].eq('BIS')] if existing is not None else None
                if self._macro_fresh(symbol, from_bis, definition['frequency']):
                    print(f"  [{symbol}] BIS still fresh, not downloaded (BIS rows through "
                          f"{from_bis['Date'].max()}).", flush=True)
                else:
                    start = self._macro_incremental_start(from_bis)
                    if start is None:
                        start = (pd.Timestamp(datetime.date.today())
                                 - pd.DateOffset(years=MACRO_MAX_HISTORY_YEARS)).date()
                    frame = self.download_bis_series(definition, start)
                    frame = self._macro_normalize(frame.assign(
                        Symbol=symbol, Series=definition['series'], Name=definition['name'],
                        Unit=definition['unit'], Source='BIS', Frequency=definition['frequency'],
                        Description=definition['description'])) if frame is not None else None
                    if frame is None or frame.empty:
                        print(f"  [{symbol}] No new BIS data since {start}.", flush=True)
                    else:
                        existing = self._macro_write(symbol, frame, existing)
                        print(self._macro_change_line(
                            symbol, existing, f"{len(frame):,} BIS rows fetched from {start}"), flush=True)
                    self._record_macro_check(symbol)
            except Exception as e:
                print(f"  [{symbol}] BIS update failed: {type(e).__name__}: {e}", flush=True)
            if not definition.get('rbi_label'):
                continue
            try:
                today = datetime.date.today()
                if existing is not None and existing['Date'].eq(today).any() \
                        and existing.loc[existing['Date'].eq(today), 'Source'].eq('BIS').all():
                    continue
                rate = self.download_rbi_rate(definition['rbi_label'])
                stamp = pd.DataFrame([{
                    'Date': today, 'Symbol': symbol, 'Value': rate,
                    'Series': f"RBI home page: {definition['rbi_label']}", 'Name': definition['name'],
                    'Unit': definition['unit'], 'Source': 'RBI', 'Frequency': definition['frequency'],
                    'Description': f"{definition['rbi_label']} RBI's home page showed on this date; "
                                   f"replaced by the BIS value once BIS publishes the day.",
                }])
                combined = self._macro_write(symbol, stamp, existing)
                change = '' if any(combined.attrs['changes']) else ', unchanged'
                print(f"  [{symbol}] RBI home page {today}: {rate:.2f}%{change} -> {len(combined):,} total.",
                      flush=True)
            except Exception as e:
                print(f"  [{symbol}] RBI rate not stored: {type(e).__name__}: {e}", flush=True)

    def download_rbi_rate(self, label: str) -> float:
        """The rate RBI's home page lists under `label` in its policy rates box (Pillar 2)."""
        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            try:
                response = requests.get(RBI_HOME_URL, headers={'User-Agent': HEADERS['User-Agent']},
                                        timeout=40 + attempt * 15)
                response.raise_for_status()
                return self._parse_rbi_rate(response.content, label)
            except (requests.exceptions.RequestException, DownloadFailedError) as e:
                last_error = e
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
        raise DownloadFailedError(f"RBI home page download failed: {last_error}")

    @staticmethod
    def _parse_rbi_rate(content: bytes, label: str) -> float:
        """The percentage in the cell beside the table header `label` (e.g. ': 6.00%')."""
        wanted = re.sub(r'\s+', ' ', label).strip().lower()
        for header in BeautifulSoup(content, 'html.parser').find_all('th'):
            if re.sub(r'\s+', ' ', header.get_text(' ', strip=True)).lower() != wanted:
                continue
            cell = header.find_next_sibling('td')
            match = re.search(r'(\d+(?:\.\d+)?)\s*%', cell.get_text(' ', strip=True)) if cell else None
            if match and 0 < float(match.group(1)) < 25:
                return float(match.group(1))
            raise DownloadFailedError(f"Unreadable RBI '{label}' cell: {cell}")
        raise DownloadFailedError(f"RBI home page lists no '{label}'")

    def download_ccil_10y(self) -> pd.DataFrame:
        """The 10-year central G-Sec benchmark yield CCIL shows for the latest day (Pillar 2)."""
        last_error = None
        for attempt in range(self.MACRO_MAX_RETRIES):
            try:
                response = requests.get(CCIL_YIELDS_URL, headers={'User-Agent': HEADERS['User-Agent']},
                                        timeout=40 + attempt * 15)
                response.raise_for_status()
                return self._parse_ccil_10y(response.content)
            except (requests.exceptions.RequestException, DownloadFailedError) as e:
                last_error = e
                if attempt < self.MACRO_MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
        raise DownloadFailedError(f"CCIL yields download failed: {last_error}")

    @staticmethod
    def _parse_ccil_10y(content: bytes) -> pd.DataFrame:
        """IN10Y from CCIL's tenor-wise yields table: the 9Y-10Y central government (not SGS) row."""
        table = BeautifulSoup(content, 'html.parser').find('table', id='dtTable')
        if table is None:
            raise DownloadFailedError("CCIL page has no yields table (dtTable)")
        for tr in table.find_all('tr'):
            cells = [td.get_text(' ', strip=True) for td in tr.find_all('td')]
            if len(cells) < 4 or cells[1] != CCIL_10Y_BUCKET or 'SGS' in cells[2].upper():
                continue
            date = pd.to_datetime(cells[0][:10], format='%Y-%m-%d', errors='coerce')
            ytm = pd.to_numeric(cells[3], errors='coerce')
            if pd.isna(date) or pd.isna(ytm):
                raise DownloadFailedError(f"Unreadable CCIL 10-year row: {cells}")
            return pd.DataFrame([{
                'Date': date, 'Symbol': 'IN10Y', 'Value': float(ytm),
                'Series': f"CCIL tenor-wise indicative yield {CCIL_10Y_BUCKET}",
                'Name': 'India 10-Year Benchmark G-Sec Yield', 'Unit': 'Percent',
                'Source': 'CCIL', 'Frequency': 'Daily',
                'Description': f"CCIL indicative yield to maturity of the 10-year benchmark, "
                               f"{cells[2]}. CCIL shows only the latest day, so history starts "
                               f"with the first run; IN10YM is the monthly OECD backfill.",
            }])
        raise DownloadFailedError(f"CCIL table has no {CCIL_10Y_BUCKET} central government security")

    def update_ccil_10y(self):
        """Pillar 2: stores the latest CCIL 10-year benchmark yield.

        Read on every run: CCIL shows only its latest day, so a day not stored before CCIL
        moves on to the next is lost for good.
        """
        print("\n--- Pillar 2: India 10-Year G-Sec Yield (CCIL, latest day) ---", flush=True)
        try:
            frame = self.download_ccil_10y()
        except Exception as e:
            print(f"  [IN10Y] Not updated; stored data retained: {type(e).__name__}: {e}", flush=True)
            return
        self._write_latest_rows(frame)

    def download_gift_nifty_quote(self) -> Optional[pd.DataFrame]:
        """The GIFT Nifty quote in NSE's market-status feed (Pillar 3)."""
        content = self._download_file(NSE_MARKET_STATUS_URL, referer=f"{BASE_URL}/")
        return self._parse_gift_nifty_quote(content) if content else None

    @staticmethod
    def _parse_gift_nifty_quote(content: bytes) -> Optional[pd.DataFrame]:
        """One row stamped with the quote's own time (IST), not the time it was fetched."""
        try:
            payload = json.loads(content)
        except ValueError as e:
            raise DownloadFailedError(f"NSE market status is not JSON: {e}") from e
        quote = payload.get('giftnifty') if isinstance(payload, dict) else None
        if not isinstance(quote, dict) or not quote:
            return None

        def number(key):
            value = pd.to_numeric(pd.Series([quote.get(key)]), errors='coerce').iloc[0]
            return float(value) if pd.notna(value) else np.nan

        stamp = pd.to_datetime(str(quote.get('TIMESTMP', '')).strip(), format='%d-%b-%Y %H:%M',
                               errors='coerce')
        expiry = pd.to_datetime(str(quote.get('EXPIRYDATE', '')).strip(), format='%d-%b-%Y',
                                errors='coerce')
        if pd.isna(stamp) or pd.isna(expiry) or not np.isfinite(number('LASTPRICE')):
            raise DownloadFailedError(f"Incomplete GIFT Nifty quote: {quote}")
        return pd.DataFrame([{
            'Timestamp': stamp, 'Date': stamp.date(), 'Symbol': 'GIFTNIFTY', 'Instrument': 'FUTIDX',
            'Expiry': expiry.date(), 'Last Price': number('LASTPRICE'),
            'Day Change': number('DAYCHANGE'), 'Pct Change': number('PERCHANGE'),
            'Contracts': number('CONTRACTSTRADED'), 'Fetched At': pd.Timestamp.now().floor('s'),
        }])

    def update_gift_nifty_quote(self):
        """Pillar 3: appends the current GIFT Nifty quote to GiftNifty/Live, one row per quote time."""
        print("\n--- Pillar 3: GIFT Nifty Quote (NSE market status) ---", flush=True)
        try:
            quote = self.download_gift_nifty_quote()
            if quote is None:
                print("  NSE shows no GIFT Nifty quote.", flush=True)
                return
            path = GIFTNIFTY_LIVE / GIFTNIFTY_QUOTES_FILE
            frames = [pd.read_parquet(path, engine='pyarrow'), quote] if path.exists() else [quote]
            combined = (pd.concat(frames, ignore_index=True)
                        .drop_duplicates(subset=['Timestamp', 'Expiry'], keep='last')
                        .sort_values('Timestamp', kind='stable')
                        .reset_index(drop=True))
            self._write_parquet_atomic(combined, path)
            row = quote.iloc[0]
            print(f"  [GIFTNIFTY] {row['Timestamp']:%Y-%m-%d %H:%M} IST: {row['Last Price']:,.1f} "
                  f"({row['Pct Change']:+.2f}%), expiry {row['Expiry']}; {len(combined):,} quotes "
                  f"stored.", flush=True)
        except Exception as e:
            print(f"  [GIFTNIFTY] Quote not stored: {type(e).__name__}: {e}", flush=True)

    def download_nse_holidays(self) -> Optional[pd.DataFrame]:
        """NSE's trading holidays for the current year, every segment (Pillar 6)."""
        content = self._download_file(NSE_HOLIDAYS_URL, referer=NSE_HOLIDAYS_PAGE)
        return self._parse_nse_holidays(content) if content else None

    @staticmethod
    def _parse_nse_holidays(content: bytes) -> Optional[pd.DataFrame]:
        """Date, Symbol (segment code such as CM or FO), Description, Weekday."""
        try:
            payload = json.loads(content)
        except ValueError as e:
            raise DownloadFailedError(f"NSE holiday list is not JSON: {e}") from e
        if not isinstance(payload, dict):
            raise DownloadFailedError(f"Unexpected NSE holiday list: {str(payload)[:160]}")
        rows = []
        for segment, holidays in payload.items():
            for item in holidays if isinstance(holidays, list) else []:
                day = pd.to_datetime(str(item.get('tradingDate', '')).strip(), format='%d-%b-%Y',
                                     errors='coerce')
                if pd.isna(day):
                    raise DownloadFailedError(f"Unreadable NSE holiday date in {segment}: {item}")
                rows.append({'Date': day.date(), 'Symbol': str(segment).strip(),
                             'Description': str(item.get('description') or '').strip(),
                             'Weekday': str(item.get('weekDay') or '').strip()})
        return pd.DataFrame(rows) if rows else None

    @staticmethod
    def _merge_holidays(stored: Optional[pd.DataFrame], fresh: pd.DataFrame) -> pd.DataFrame:
        """NSE revises a year's list in place, so fresh rows replace each segment-year they cover."""
        if stored is None or stored.empty:
            combined = fresh
        else:
            covered = set(zip(fresh['Symbol'], (day.year for day in fresh['Date'])))
            keep = [(segment, day.year) not in covered
                    for segment, day in zip(stored['Symbol'], stored['Date'])]
            combined = pd.concat([stored[keep], fresh], ignore_index=True)
        return combined.sort_values(['Date', 'Symbol'], kind='stable').reset_index(drop=True)

    def update_nse_holidays(self):
        """Pillar 6: merges NSE's current holiday list into Calendar/Processed."""
        print("\n--- Pillar 6: NSE Trading Holidays ---", flush=True)
        try:
            fresh = self.download_nse_holidays()
            if fresh is None or not fresh['Symbol'].eq('CM').any():
                print("  NSE returned no capital-market holiday list; stored calendar kept.", flush=True)
                return
            path = CALENDAR_PROCESSED / NSE_HOLIDAYS_FILE
            stored = (self._restore_date_columns(pd.read_parquet(path, engine='pyarrow'))
                      if path.exists() else None)
            combined = self._merge_holidays(stored, fresh)
            self._write_parquet_atomic(combined, path)
            upcoming = sorted(day for day in fresh.loc[fresh['Symbol'].eq('CM'), 'Date']
                              if day >= datetime.date.today())
            print(f"  {len(fresh):,} holidays in {fresh['Symbol'].nunique()} segments for "
                  f"{sorted({day.year for day in fresh['Date']})}; {len(combined):,} stored. "
                  f"Next CM holiday: {upcoming[0] if upcoming else 'none listed'}.", flush=True)
        except Exception as e:
            print(f"  Holidays not updated; stored calendar kept: {type(e).__name__}: {e}", flush=True)

    @staticmethod
    def _read_macro_events(path: Path) -> pd.DataFrame:
        """The hand-kept event table, validated: ISO dates, known events, one row per date and event."""
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = {'Date', 'Event', 'Country', 'Description', 'Source'} - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} lacks columns {sorted(missing)}")
        frame = frame.apply(lambda column: column.str.strip())
        dates = pd.to_datetime(frame['Date'], format='%Y-%m-%d', errors='coerce')
        if dates.isna().any():
            raise ValueError(f"{path.name} has unreadable dates, e.g. {frame.loc[dates.isna(), 'Date'].iloc[0]!r}")
        unknown = sorted(set(frame['Event']) - set(MACRO_EVENT_TYPES))
        if unknown:
            raise ValueError(f"{path.name} has unknown events {unknown}; expected {MACRO_EVENT_TYPES}")
        events = pd.DataFrame({'Date': dates.dt.date, 'Symbol': frame['Event'],
                               'Country': frame['Country'], 'Description': frame['Description'],
                               'Source': frame['Source']})
        repeated = events[events.duplicated(['Date', 'Symbol'], keep=False)]
        if not repeated.empty:
            raise ValueError(f"{path.name} lists {repeated['Symbol'].iloc[0]} on "
                             f"{repeated['Date'].iloc[0]} more than once")
        return events.sort_values(['Date', 'Symbol'], kind='stable').reset_index(drop=True)

    def update_macro_events(self):
        """Pillar 6: copies the event table into Calendar/Processed and flags an expiring schedule."""
        print("\n--- Pillar 6: Macro Event Calendar (FOMC, US CPI, RBI) ---", flush=True)
        try:
            events = self._read_macro_events(MACRO_EVENTS_CSV)
        except (OSError, ValueError) as e:
            print(f"  Not updated; stored calendar kept: {e}", flush=True)
            return
        path = CALENDAR_PROCESSED / MACRO_EVENTS_FILE
        try:
            # The CSV holds every event, so an unreadable stored copy is simply rewritten.
            try:
                stored = (self._restore_date_columns(pd.read_parquet(path, engine='pyarrow'))
                          if path.exists() else None)
            except Exception:
                stored = None
            if stored is None or not stored.equals(events):
                self._write_parquet_atomic(events, path)
        except Exception as e:
            print(f"  {MACRO_EVENTS_FILE} not written: {type(e).__name__}: {e}", flush=True)
        lead = datetime.date.today() + datetime.timedelta(days=MACRO_EVENTS_MIN_LEAD_DAYS)
        for event, dates in events.groupby('Symbol', sort=False)['Date']:
            print(f"  [{event}] {len(dates):,} dates, {dates.min()} to {dates.max()}.", flush=True)
        for event in SCHEDULED_EVENT_TYPES:
            dates = events.loc[events['Symbol'].eq(event), 'Date']
            if dates.empty or dates.max() < lead:
                print(f"  [{event}] Schedule ends {dates.max() if not dates.empty else 'nowhere'}: add "
                      f"the next schedule to {MACRO_EVENTS_CSV.name} once it is published.", flush=True)

    @staticmethod
    def _breadth_counts(path: Path) -> Optional[tuple]:
        """(advances, declines, unchanged) among one Equity raw day's BREADTH_SERIES rows."""
        try:
            columns = ['Series', 'Close', 'Prev Close']
            if not set(columns).issubset(pq.read_schema(path).names):
                return None
            frame = pq.read_table(path, columns=columns).to_pandas()
        except Exception:
            return None
        close = pd.to_numeric(frame['Close'], errors='coerce')
        previous = pd.to_numeric(frame['Prev Close'], errors='coerce')
        counted = (frame['Series'].astype(str).str.strip().str.upper().isin(BREADTH_SERIES)
                   & close.notna() & (previous > 0))
        close, previous = close[counted], previous[counted]
        return int((close > previous).sum()), int((close < previous).sum()), int((close == previous).sum())

    def update_market_breadth(self):
        """Pillar 6: advance/decline counts for stored Equity days not yet counted."""
        print("\n--- Pillar 6: Market Breadth (NSE Equity bhavcopy) ---", flush=True)
        existing = {symbol: self._macro_read(symbol) for symbol in BREADTH_SYMBOLS}
        # A day is done once every count series holds it, so a failed write is recounted.
        # NSEADR is left out: it rightly has no row on days without decliners.
        counted = set.intersection(*[
            set(existing[symbol]['Date']) if existing[symbol] is not None else set()
            for symbol in ('NSEADV', 'NSEDEC', 'NSEUNCH')])
        days = {}
        for path in EQUITY_RAW.glob("cm_*.parquet"):
            match = RAW_DAY_FILE.match(path.name)
            if not match or match.group('copy'):
                continue
            try:
                day = datetime.datetime.strptime(match.group('day'), '%Y%m%d').date()
            except ValueError:
                continue
            if day not in counted:
                days[day] = path
        if not days:
            print("  No new Equity days to count.", flush=True)
            return
        print(f"  Counting {len(days):,} Equity days...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = dict(zip(days, pool.map(self._breadth_counts, days.values())))
        unreadable = sorted(day for day, value in counts.items() if value is None)
        if unreadable:
            print(f"  {len(unreadable)} Equity days unreadable or without Close/Prev Close "
                  f"(e.g. {unreadable[0]}); retried next run.", flush=True)
        frame = pd.DataFrame([(day, *value) for day, value in counts.items() if value is not None],
                             columns=['Date', 'Advances', 'Declines', 'Unchanged'])
        if frame.empty:
            return
        series = '/'.join(BREADTH_SERIES)
        ratio = frame['Advances'] / frame['Declines'].where(frame['Declines'] > 0)
        definitions = {
            'NSEADV': (frame['Advances'], 'NSE Advancing Stocks', 'Count',
                       f"{series}-series stocks closing above their previous close."),
            'NSEDEC': (frame['Declines'], 'NSE Declining Stocks', 'Count',
                       f"{series}-series stocks closing below their previous close."),
            'NSEUNCH': (frame['Unchanged'], 'NSE Unchanged Stocks', 'Count',
                        f"{series}-series stocks closing at their previous close."),
            'NSEADR': (ratio, 'NSE Advance/Decline Ratio', 'Ratio',
                       f"Advancing over declining {series}-series stocks; days without "
                       f"decliners are left out."),
        }
        for symbol, (values, name, unit, description) in definitions.items():
            try:
                out = pd.DataFrame({'Date': frame['Date'], 'Value': values, 'Symbol': symbol,
                                    'Series': f"NSE Equity bhavcopy {series}", 'Name': name,
                                    'Unit': unit, 'Source': 'Derived', 'Frequency': 'Daily',
                                    'Description': description + " Counted from the stored "
                                                   "Equity bhavcopy (Close vs Prev Close)."})
                combined = self._macro_write(symbol, out, existing[symbol])
                print(self._macro_change_line(symbol, combined, f"{len(frame):,} days counted"),
                      flush=True)
            except Exception as e:
                print(f"  [{symbol}] Update failed: {type(e).__name__}: {e}", flush=True)

    def _migrate_data_store(self):
        """Applies one-time repairs to data written by earlier versions.

        A repair only deletes files that the normal download and merge then
        rebuild, and is recorded in MIGRATIONS_FILE once done, so it runs once
        per data store. A fresh install has nothing to repair.
        """
        applied = set()
        if MIGRATIONS_FILE.exists():
            try:
                applied = set(json.loads(MIGRATIONS_FILE.read_text()))
            except (ValueError, TypeError) as e:
                print(f"Warning: unreadable {MIGRATIONS_FILE.name} ({e}); re-checking repairs.")
        repairs = [
            ('rebuild-collapsed-rows', self._rebuild_collapsed_categories),
            ('redownload-incomplete-indices', self._redownload_incomplete_indices),
            # Replaces 'rebuild-normalised-reports', whose copy rule could drop short-sale
            # rows when a sync-conflict copy was present; stores that ran it rebuild again.
            ('rebuild-report-layouts', self._rebuild_normalised_reports),
        ]
        for name, repair in repairs:
            if name in applied:
                continue
            try:
                repair()
                applied.add(name)
                MIGRATIONS_FILE.write_text(json.dumps(sorted(applied), indent=2))
            except Exception as e:
                print(f"Warning: one-time repair '{name}' did not finish "
                      f"({type(e).__name__}: {e}); it resumes on the next run.", flush=True)

    def _rebuild_collapsed_categories(self):
        """Rebuilds categories whose earlier merges could drop distinct rows.

        Rows sharing Date and Symbol (EQ and bond series, Market Activity
        lines, short sales, WDM trades) collapsed into one whenever an older
        day was merged late. The raw day files still hold every row.
        """
        for label, raw_dir, raw_prefix, processed_dir in [
                ("Equity", EQUITY_RAW, "cm", EQUITY_PROCESSED),
                ("Price Band", PRICEBAND_RAW, "pb", PRICEBAND_PROCESSED),
                ("Delivery Positions", DELIVERY_RAW, "del", DELIVERY_PROCESSED),
                ("Market Activity", MARKETACTIVITY_RAW, "ma", MARKETACTIVITY_PROCESSED),
                ("Short Selling", SHORTSELLING_RAW, "ss", SHORTSELLING_PROCESSED),
                ("WDM Daily", WDM_RAW, "wdm", WDM_PROCESSED)]:
            self._rebuild_from_raw(raw_dir, raw_prefix, processed_dir, label)

    def _rebuild_normalised_reports(self):
        """Rebuilds the categories whose stored layout the merge now corrects.

        Market Activity gained a column per day (named after the date), WDM kept
        dates in its symbol and column names, and older Short Selling days were
        stored under UNKNOWN. Their raw files keep every row, and the merge now
        reads them in the corrected layout.
        """
        for label, raw_dir, raw_prefix, processed_dir in [
                ("Market Activity", MARKETACTIVITY_RAW, "ma", MARKETACTIVITY_PROCESSED),
                ("Short Selling", SHORTSELLING_RAW, "ss", SHORTSELLING_PROCESSED),
                ("WDM Daily", WDM_RAW, "wdm", WDM_PROCESSED)]:
            self._rebuild_from_raw(raw_dir, raw_prefix, processed_dir, label)

    @staticmethod
    def _rebuild_from_raw(raw_dir: Path, raw_prefix: str, processed_dir: Path, label: str):
        """Deletes a category's processed files so the next merge rebuilds them from raw.

        Skipped, with a warning, unless every raw file in the merge record
        still exists and is readable, since the processed files could
        otherwise hold the only copy. Processed files go first and the record
        last, so an interrupted repair resumes on the next run.
        """
        stamp = raw_dir / f".merged_{raw_prefix}.txt"
        processed = sorted(processed_dir.glob("*.parquet"))
        if processed:
            merged = stamp.read_text().strip().splitlines() if stamp.exists() else []
            unusable = 0
            for name in merged:
                try:
                    pq.read_metadata(raw_dir / name)
                except Exception:
                    unusable += 1
            if not merged or unusable:
                reason = (f"{unusable} merged raw files are missing or unreadable" if merged
                          else "no record of which raw files were merged")
                print(f"  [{label}] Warning: not rebuilt from raw ({reason}); "
                      f"processed files kept as they are.", flush=True)
                return
            print(f"  [{label}] One-time repair: rebuilding {len(processed)} processed "
                  f"files from raw data.", flush=True)
            for path in processed:
                path.unlink()
        shutil.rmtree(raw_dir / ".retry", ignore_errors=True)
        stamp.unlink(missing_ok=True)

    @staticmethod
    def _redownload_incomplete_indices():
        """Deletes raw index days saved without NIFTY so they are downloaded again.

        Earlier versions did not recognise NSE's pre-2016 index names ("S&P
        CNX Nifty", "CNX Bank") or the 2010-2011 PR-file columns, so those days
        were stored without the indices. Processed files keep their rows. The
        merge record is updated before deleting, so a re-downloaded day is
        always merged even if this repair is interrupted.
        """
        incomplete = []
        for path in sorted(INDICES_RAW.glob("idx_*.parquet")):
            try:
                symbols = pq.read_table(path, columns=['Symbol']).column('Symbol').to_pylist()
                complete = 'NIFTY' in {str(symbol).strip() for symbol in symbols}
            except Exception:
                complete = False
            if not complete:
                incomplete.append(path)
        if not incomplete:
            return
        print(f"  [Indices] One-time repair: re-downloading {len(incomplete)} days "
              f"saved without NIFTY.", flush=True)
        stamp = INDICES_RAW / ".merged_idx.txt"
        if stamp.exists():
            names = {path.name for path in incomplete}
            kept = [name for name in stamp.read_text().strip().splitlines() if name not in names]
            stamp.write_text('\n'.join(kept))
        for path in incomplete:
            path.unlink()

    def _retry_nodata_sample(self, download_fn, raw_dir, raw_prefix, processed_dir, label):
        """Retries a random sample of .nodata days to recover falsely-marked dates.

        Picks up to NODATA_RETRY_SAMPLE random .nodata files, attempts to
        download them again.  On success the .nodata marker is replaced with
        the actual parquet file and the data is merged into processed output.
        On failure the .nodata marker stays (day remains skipped).
        """
        nodata_files = list(raw_dir.glob(f"{raw_prefix}_*.nodata"))
        if not nodata_files:
            return

        sample_size = min(self.NODATA_RETRY_SAMPLE, len(nodata_files))
        sample = random.sample(nodata_files, sample_size)

        # Always include today's .nodata if it exists (requirement: always
        # retry today's date on every run — unless today is a weekend
        # and not Budget day, in which case .nodata_weekend applies)
        today = datetime.date.today()
        today_is_trading = today.weekday() < 5 or (today.month, today.day) == BUDGET_DAY
        if today_is_trading:
            today_nodata = raw_dir / f"{raw_prefix}_{today.strftime('%Y%m%d')}.nodata"
            if today_nodata.exists() and today_nodata not in sample:
                sample.append(today_nodata)

        # Extract dates from filenames
        retry_items = []
        for nf in sample:
            try:
                date_str = nf.stem.split('_', 1)[1]  # e.g. "20240115"
                day = datetime.datetime.strptime(date_str, '%Y%m%d').date()
                retry_items.append((day, nf))
            except (IndexError, ValueError):
                continue

        if not retry_items:
            return

        print(f"  [{label}] Retrying {len(retry_items)} random no-data days...", flush=True)
        recovered = 0

        for day, nodata_path in retry_items:
            try:
                _, df = download_fn(day)
            except (HTTP403Error, DownloadFailedError):
                df = None
            except Exception:
                df = None

            if df is not None:
                # Success — save raw file and remove the .nodata marker
                raw_file = raw_dir / f"{raw_prefix}_{day.strftime('%Y%m%d')}.parquet"
                try:
                    for _c in df.columns:
                        if df[_c].dtype == object and _c not in DATE_COLUMNS:
                            _conv = pd.to_numeric(df[_c], errors='coerce')
                            if _conv.notna().sum() >= df[_c].notna().sum() * 0.5:
                                df[_c] = _conv
                            else:
                                df[_c] = df[_c].astype(str)
                    self._write_parquet_atomic(df, raw_file)
                    nodata_path.unlink(missing_ok=True)
                    recovered += 1
                    print(f"    Recovered {day}", flush=True)
                except Exception as e:
                    print(f"    Failed to save recovered data for {day}: {e}")

        if recovered > 0:
            print(f"  [{label}] Recovered {recovered}/{len(retry_items)} days. Merging...", flush=True)
            self.merge_raw_to_processed(raw_dir, raw_prefix, processed_dir, label)
        else:
            print(f"  [{label}] No data recovered from {len(retry_items)} retries.", flush=True)

    def _concurrent_download(self, days, download_fn, raw_dir, raw_prefix, label):
        """Downloads data for multiple days, newest first, skipping already-downloaded days.

        Downloads in reverse chronological order (newest first) in batches.
        If 5 consecutive days return HTTP 403, assumes older data is not available
        and stops going further back for this category.
        """
        if not days:
            print(f"  No new {label} days to download.", flush=True)
            return

        # Today's date should always be re-attempted on trading days —
        # delete any stale .nodata marker so it is not skipped below.
        # On weekends (except Budget day Feb 1), normal .nodata_weekend applies.
        today = datetime.date.today()
        today_is_trading = today.weekday() < 5 or (today.month, today.day) == BUDGET_DAY
        if today_is_trading:
            today_nodata = raw_dir / f"{raw_prefix}_{today.strftime('%Y%m%d')}.nodata"
            if today_nodata.exists():
                today_nodata.unlink(missing_ok=True)

        # Skip days that already have raw files, .nodata, or .nodata_weekend markers.
        # This avoids redundant HTTP requests on subsequent runs.
        days_to_download = []
        skipped = 0
        nodata_skipped = 0
        weekend_skipped = 0
        weekend_marked = 0
        for day in days:
            ds = day.strftime('%Y%m%d')
            raw_file = raw_dir / f"{raw_prefix}_{ds}.parquet"
            nodata_file = raw_dir / f"{raw_prefix}_{ds}.nodata"
            nodata_wknd = raw_dir / f"{raw_prefix}_{ds}.nodata_weekend"
            if raw_file.exists():
                skipped += 1
            elif nodata_wknd.exists():
                weekend_skipped += 1
            elif nodata_file.exists():
                nodata_skipped += 1
            elif day.weekday() >= 5 and (day.month, day.day) != BUDGET_DAY:
                # Weekend (Sat=5, Sun=6) — no trading, skip without requesting
                # Exception: Feb 1 (Budget day) is always a trading day
                try:
                    nodata_wknd.touch(exist_ok=True)
                except OSError:
                    pass
                weekend_marked += 1
            else:
                days_to_download.append(day)

        skip_parts = []
        if skipped > 0:
            skip_parts.append(f"{skipped} downloaded")
        if nodata_skipped > 0:
            skip_parts.append(f"{nodata_skipped} no-data")
        if weekend_skipped > 0:
            skip_parts.append(f"{weekend_skipped} weekend(cached)")
        if weekend_marked > 0:
            skip_parts.append(f"{weekend_marked} weekend(new)")
        if skip_parts:
            print(f"  [{label}] Skipping {' + '.join(skip_parts)}, {len(days_to_download)} remaining.", flush=True)

        if not days_to_download:
            print(f"  [{label}] All days already downloaded.", flush=True)
            return

        # Reverse: process newest days first (more likely to succeed, updates faster)
        days_to_download = list(reversed(days_to_download))

        total = len(days_to_download)
        done_count = 0
        success_count = 0
        failed_days = []
        consecutive_403 = 0
        MAX_CONSECUTIVE_403 = 5
        stopped_early = False
        last_progress_time = time.time()
        print(f"  Downloading {total} days of {label} data (newest first, {self.MAX_WORKERS} workers)...", flush=True)

        # Process in batches to allow concurrent downloads while tracking 403 streaks.
        # Batch size = MAX_WORKERS * 5 to balance parallelism with 403 detection.
        BATCH_SIZE = self.MAX_WORKERS * 5  # e.g. 20 days per batch
        for batch_start in range(0, total, BATCH_SIZE):
            if stopped_early:
                break

            # Pause between batches to stay under rate limits
            if batch_start > 0:
                time.sleep(self.BATCH_COOLDOWN)

            batch_end = min(batch_start + BATCH_SIZE, total)
            batch_days = days_to_download[batch_start:batch_end]

            with ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
                futures = {executor.submit(download_fn, day): day for day in batch_days}

                # Collect results keyed by day
                batch_results = {}  # day -> ('ok', df) | ('403',) | ('fail',)
                for future in as_completed(futures):
                    day = futures[future]
                    done_count += 1
                    try:
                        _, df = future.result()
                        if df is not None:
                            try:
                                # Safety net: coerce any remaining mixed-type
                                # object columns so pyarrow can serialise them.
                                for _c in df.columns:
                                    if df[_c].dtype == object and _c not in DATE_COLUMNS:
                                        _conv = pd.to_numeric(df[_c], errors='coerce')
                                        if _conv.notna().sum() >= df[_c].notna().sum() * 0.5:
                                            df[_c] = _conv
                                        else:
                                            df[_c] = df[_c].astype(str)
                                self._write_parquet_atomic(
                                    df, raw_dir / f"{raw_prefix}_{day.strftime('%Y%m%d')}.parquet")
                            except (OSError, IOError) as e:
                                print(f"  [{label}] Failed to save raw file for {day}: {e}")
                            batch_results[day] = ('ok', df)
                            success_count += 1
                        else:
                            # Genuine 404 / empty data — save marker to avoid retrying
                            # Exception: never create .nodata for today (trading days
                            # only) — data may appear later in the day; retry next run.
                            if not (day == today and today_is_trading):
                                nodata = raw_dir / f"{raw_prefix}_{day.strftime('%Y%m%d')}.nodata"
                                try:
                                    nodata.touch(exist_ok=True)
                                except OSError:
                                    pass
                            batch_results[day] = ('nodata',)
                            failed_days.append(day)
                    except HTTP403Error:
                        batch_results[day] = ('403',)
                        failed_days.append(day)
                    except DownloadFailedError:
                        # Transient failure (timeout, connection, parse error, etc.)
                        # Do NOT create .nodata — data may exist, retry next run
                        batch_results[day] = ('fail',)
                        failed_days.append(day)
                    except Exception as e:
                        # Unexpected error — also do NOT create .nodata
                        print(f"  [{label}] Error for {day}: {type(e).__name__}: {e}")
                        batch_results[day] = ('fail',)
                        failed_days.append(day)

            # Check consecutive 403 streak in date order (newest first = batch_days order).
            # If we hit MAX_CONSECUTIVE_403 in a row, older data is likely unavailable
            # on NSE, so stop going further back for this category.
            for day in batch_days:
                result = batch_results.get(day, ('fail',))
                if result[0] == '403':
                    consecutive_403 += 1
                    if consecutive_403 >= MAX_CONSECUTIVE_403:
                        remaining = total - done_count
                        print(f"  [{label}] {MAX_CONSECUTIVE_403} consecutive 403 errors — "
                              f"older data not available. Skipping {remaining} remaining days.", flush=True)
                        stopped_early = True
                        break
                else:
                    consecutive_403 = 0  # Reset on any non-403 result

            now = time.time()
            if now - last_progress_time >= 10 or done_count == total or stopped_early:
                pct = done_count * 100 // total
                print(f"  [{label}] {done_count}/{total} ({pct}%) days processed, "
                      f"{success_count} successful, {len(failed_days)} failed", flush=True)
                last_progress_time = now

        final_failed = done_count - success_count
        msg = f"  [{label}] Download complete: {success_count}/{done_count} days successful."
        if stopped_early:
            msg += f" (stopped early — old data unavailable)"
        elif final_failed > 0:
            msg += f" ({final_failed} days failed)"
        print(msg, flush=True)

    def run_incremental_update(self):
        """Main loop to download and update all data categories.

        Downloads from today backwards to DEFAULT_START_DATE (2010).
        Already-downloaded days are automatically skipped (raw file on disk).
        If 5 consecutive 403 errors are hit going backwards, that category
        stops and the next category begins.

        For each category the pipeline is:
          1. Retry a random sample of .nodata days (recover false negatives)
          2. Download missing days concurrently (newest-first)
          3. Merge raw day-parquet files into per-symbol processed files
        Categories whose reports start later (CATEGORY_START_DATES) are not requested
        before their first day. One-time repairs for data written by earlier versions
        run first; market-regime pillar sources run before the NSE categories, and
        breadth and sector ratios, which use the NSE days just merged, after them.
        Macro series are downloaded only while stale (see _macro_is_fresh), and a series
        file is rewritten only when its rows change.
        """
        print("Starting Incremental Update...")
        t0 = time.time()
        self._migrate_data_store()

        # All categories download from DEFAULT_START_DATE to today (newest first).
        # Already-downloaded days are skipped automatically (raw file exists on disk).
        # If 5 consecutive 403 errors are hit working backwards, that category stops.
        today = datetime.date.today()
        all_days = self.get_trading_days(DEFAULT_START_DATE, today)

        self.update_fred_series()
        self.update_worldbank_series()
        self.update_yahoo_series()
        self.update_macro_ratios()
        self.update_market_regime_pillars()
        self.update_japan_series()
        self.update_schiller_series()

        # ── Category list ──────────────────────────────────────────────
        # Comment out any line below to skip that category entirely.
        categories = [
            ("Equity",             self._download_day_cm,  EQUITY_RAW,        "cm",  EQUITY_PROCESSED),
            ("Derivatives",        self._download_day_fo,  DERIVATIVES_RAW,   "fo",  DERIVATIVES_PROCESSED),
            ("Indices",            self._download_day_idx, INDICES_RAW,       "idx", INDICES_PROCESSED),
            ("Short Selling",      self._download_day_ss,  SHORTSELLING_RAW,  "ss",  SHORTSELLING_PROCESSED),
            ("Volatility",         self._download_day_vol, VOLATILITY_RAW,    "vol", VOLATILITY_PROCESSED),
            ("Market Activity",    self._download_day_ma,  MARKETACTIVITY_RAW,"ma",  MARKETACTIVITY_PROCESSED),
            ("Price Band",         self._download_day_pb,  PRICEBAND_RAW,     "pb",  PRICEBAND_PROCESSED),
            ("PE Ratio",           self._download_day_pe,  PERATIO_RAW,       "pe",  PERATIO_PROCESSED),
            ("Corporate Bonds",    self._download_day_cb,  CORPBONDS_RAW,     "cb",  CORPBONDS_PROCESSED),
            ("Delivery Positions", self._download_day_del, DELIVERY_RAW,      "del", DELIVERY_PROCESSED),
            ("WDM Daily",          self._download_day_wdm, WDM_RAW,           "wdm", WDM_PROCESSED),
            # Pillar 1: participant positioning (F&O open interest by Client/DII/FII/Pro)
            ("Participant OI",     self._download_day_poi, PARTICIPANTOI_RAW, "poi", PARTICIPANTOI_PROCESSED),
            # Pillar 3: GIFT Nifty overnight cue (NSE IX futures bhavcopy)
            ("GIFT Nifty",         self._download_day_gift, GIFTNIFTY_RAW,    "gift", GIFTNIFTY_PROCESSED),
        ]

        for label, download_fn, raw_dir, prefix, processed_dir in categories:
            print(f"\n--- {label} ---", flush=True)
            cat_t0 = time.time()

            # Spot-check: retry a random sample of .nodata days to recover any
            # dates that were falsely marked due to transient failures
            self._retry_nodata_sample(download_fn, raw_dir, prefix, processed_dir, label)

            first_day = CATEGORY_START_DATES.get(prefix, DEFAULT_START_DATE)
            days = [day for day in all_days if day >= first_day]
            self._concurrent_download(days, download_fn, raw_dir, prefix, label)
            self.merge_raw_to_processed(raw_dir, prefix, processed_dir, label)
            cat_elapsed = time.time() - cat_t0

            # Diagnostics: file counts and sizes
            raw_files = list(raw_dir.glob(f"{prefix}_*.parquet"))
            nodata_files = list(raw_dir.glob(f"{prefix}_*.nodata"))
            weekend_files = list(raw_dir.glob(f"{prefix}_*.nodata_weekend"))
            proc_files = list(processed_dir.glob("*.parquet"))
            raw_size = sum(f.stat().st_size for f in raw_files) / (1024 * 1024)
            proc_size = sum(f.stat().st_size for f in proc_files) / (1024 * 1024)
            print(f"  [{label}] {len(raw_files)} raw files ({raw_size:.1f} MB), "
                  f"{len(nodata_files)} no-data + {len(weekend_files)} weekend markers, "
                  f"{len(proc_files)} processed files ({proc_size:.1f} MB), "
                  f"took {cat_elapsed:.1f}s", flush=True)
            print(f"  {label} update done.", flush=True)

        # Pillar 6: breadth counts the Equity days merged above; sector ratios use
        # the index closes merged above. A failure here never skips the steps after it.
        for step in (self.update_market_breadth,
                     lambda: self.update_macro_ratios(SECTOR_RATIOS, "Pillar 6: Sector Ratios")):
            try:
                step()
            except Exception as e:
                print(f"  Pillar 6 step failed; stored data kept: {type(e).__name__}: {e}",
                      flush=True)
        self.update_india_schiller_series()
        elapsed = time.time() - t0
        print(f"\nUpdate Complete. Total time: {elapsed:.1f}s")

def main():
    # Legacy Windows code pages cannot encode this script's Unicode output.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description='Refresh NSE and macro market data.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--japan-only', action='store_true',
                       help='Refresh only Japan macro series, without contacting NSE.')
    group.add_argument('--schiller-only', action='store_true',
                       help='Refresh only US Schiller valuation sources.')
    group.add_argument('--india-schiller-only', action='store_true',
                       help='Refresh Indian CPI and valuations from stored NSE NIFTY history.')
    parser.add_argument('--force', action='store_true',
                        help='Download every macro series, even those still fresh, and ask DalalOS '
                             'again without waiting.')
    args = parser.parse_args()
    macro_only = args.japan_only or args.schiller_only or args.india_schiller_only
    try:
        downloader = NSEMarketDataDownloader(initialize_nse=not macro_only)
    except FileNotFoundError as e:
        print(f"Error: {e}", flush=True)
        sys.exit(1)
    downloader.force_refresh = args.force
    print(f"Data folder: {DATA_ROOT}", flush=True)
    if args.japan_only:
        downloader.update_japan_series()
    elif args.schiller_only:
        downloader.update_schiller_series()
    elif args.india_schiller_only:
        downloader.update_india_schiller_series()
    else:
        downloader.run_incremental_update()

if __name__ == '__main__':
    main()
