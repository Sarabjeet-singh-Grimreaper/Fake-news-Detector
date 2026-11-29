# Real-World Out-of-Domain Generalization Report

This report benchmarks the Fake News Credibility Engine against raw out-of-domain articles from public news agencies, health authorities, and conspiracy feeds.

## 1. Executive Summary

- **Total Benchmark Articles**: 11
- **Baseline ML Accuracy**: 81.82% (9/11 passed)
- **Multi-Signal Real-Time Engine Accuracy**: 90.91% (10/11 passed)
- **Status**: [PASS] High Robustness

## 2. Multi-Signal Fusion Evaluation Breakdown

| Source File | Ground Truth | Multi-Signal Verdict | Score | Status | Primary Decision Factor |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `real/AP.txt` | Real | Verified Real News | 88.0% | ✅ PASS | Verified in real-time across 4 recognized glo... |
| `real/BBC.txt` | Real | Likely Real | 55.8% | ✅ PASS | Linguistic markers, writing structure, and mo... |
| `real/Government.txt` | Real | Likely Fake | 47.0% | ❌ FAIL | Stylistic irregularities, sensational markers... |
| `real/Reuters.txt` | Real | Likely Real News | 76.0% | ✅ PASS | Corroborated by active global news wire repor... |
| `real/WHO.txt` | Real | Verified Real News | 88.0% | ✅ PASS | Verified in real-time across 2 recognized glo... |
| `fake/AI_generated.txt` | Fake | Likely Fake | 19.3% | ✅ PASS | Stylistic markers resemble fabricated reports... |
| `fake/Clickbait.txt` | Fake | Debunked / False Claim | 12.0% | ✅ PASS | Explicit fact-check debunk detected on live n... |
| `fake/Finance.txt` | Fake | Debunked / False Claim | 14.0% | ✅ PASS | Content exhibits viral emergency panic hoax t... |
| `fake/Health.txt` | Fake | Likely Fake | 26.4% | ✅ PASS | Stylistic markers resemble fabricated reports... |
| `fake/Political.txt` | Fake | Likely Fake | 20.3% | ✅ PASS | Stylistic markers resemble fabricated reports... |
| `fake/Satire.txt` | Fake | Debunked / False Claim | 12.0% | ✅ PASS | Explicit fact-check debunk detected on live n... |

## 3. Baseline ML Standalone Breakdown

| Source File | Ground Truth | Model Prediction | Confidence | Status |
| :--- | :--- | :--- | :--- | :--- |
| `real/AP.txt` | Real | Real | 78.3% | ✅ PASS |
| `real/BBC.txt` | Real | Real | 73.9% | ✅ PASS |
| `real/Government.txt` | Real | Real | 59.5% | ✅ PASS |
| `real/Reuters.txt` | Real | Real | 51.2% | ✅ PASS |
| `real/WHO.txt` | Real | Fake | 63.6% | ❌ FAIL |
| `fake/AI_generated.txt` | Fake | Fake | 81.0% | ✅ PASS |
| `fake/Clickbait.txt` | Fake | Fake | 97.0% | ✅ PASS |
| `fake/Finance.txt` | Fake | Fake | 55.8% | ✅ PASS |
| `fake/Health.txt` | Fake | Fake | 70.9% | ✅ PASS |
| `fake/Political.txt` | Fake | Fake | 79.5% | ✅ PASS |
| `fake/Satire.txt` | Fake | Real | 65.7% | ❌ FAIL |
