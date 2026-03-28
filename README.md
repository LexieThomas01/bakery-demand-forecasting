# bakery-demand-forecasting
ML tool for small bakery. Predicts daily production quantities to minimize waste.

## Overview
This project builds a machine learning model to predict daily production 
quantities for a small retail bakery. The core problem is a classic 
**newsvendor problem** — bake enough to never sell out, while minimizing 
waste from unsold product at end of day.

## The Problem
Small bakeries produce perishable goods daily with no ability to carry 
inventory. Overbaking means waste. Underbaking means lost sales and 
disappointed customers. Currently, production decisions rely on intuition 
and experience. This tool aims to make that process data-driven and 
explainable.

## Approach
Using three years of historical production and sales data, combined with 
external features including weather, day of week, holidays, and scheduled 
events, the goal is to build a regression model that recommends daily 
production quantities per SKU with explainable reasoning.

**Features being explored:**
- Historical sell-through rates by SKU
- Weather data (temperature, precipitation) via Open-Meteo API
- Day of week, month, holidays
- Guaranteed/pre-order volume
- Local events and seasonal patterns

## Tech Stack
- Python, Pandas — data cleaning and feature engineering
- scikit-learn — regression modeling
- Streamlit — interactive UI for production recommendations
- Open-Meteo API — weather data

## Project Status
🚧 Currently in progress — data assembly phase

## Notes
This repository uses synthetic data to protect business privacy. 
The model architecture and methodology reflect work done on real 
operational data. This project grew from firsthand experience
as a bakery manager, where daily production numbers are
typically educated guesses with no clear feedback loop.
