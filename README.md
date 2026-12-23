# DYNILL SIMENE — Data & Machine Learning Portfolio

Computer Science graduate (Data Science major) with hands-on experience in marketing analytics for e-commerce clients, including Google Ads performance reporting and conversion tracking. Skilled in Python and machine learning. Looking to grow in data analytics and machine learning roles where I turn data into impact.

**Email:** [dynillsimene@gmail.com](dynillsimene@gmail.com) · **LinkedIn:** [linkedin.com/in/dynill/](linkedin.com/in/dynill/) · **GitHub:** [@dynill](https://github.com/dynill)

---

## Skills at a glance

| Area | Tools |
|---|---|
| Programming | Python, R, SQL |
| Machine learning | NumPy, pandas, scikit-learn, XGBoost, PyTorch, TensorFlow |
| Computer vision | YOLO11 object detection, Roboflow, image preprocessing and augmentation |
| Deployment | Flask, gunicorn, Docker, Kubernetes (local cluster with kind), Raspberry Pi 4B (edge device) |
| Data visualization | Power BI (data modeling, DAX), Tableau (parameters, calculated fields, stories) |
| Developer tools | Git, GitHub, GitHub Codespaces, Claude Code, MCP |
| Analytics & marketing | Google Ads, Google Merchant Center, Google Tag Manager |
 
---
 
## Projects
 
| # | Project | Type | Tools | Where to find it |
|---|---|---|---|---|
| 1 | [Mega-Hit Prediction (ML Zoomcamp midterm)](#1-mega-hit-prediction-ml-zoomcamp-midterm) | Machine learning + deployment | Python, XGBoost, Flask, Docker, Kubernetes | [Separate repository](https://github.com/dynill/ML-zoomcamp/tree/main/midterm-project) |
| 2 | [aIris: Wearable Night Vision Obstacle Detector (undergraduate thesis)](#2-airis-wearable-night-vision-obstacle-detector-undergraduate-thesis) | Computer vision + hardware | YOLO11, PyTorch, Raspberry Pi | [02-undergrad-thesis](02-undergrad-thesis) |
| 3 | [Global Terrorism Index Dashboard](#3-global-terrorism-index-dashboard) | Data visualization | Power BI | [03-global-terrorism-index-powerbi](03-global-terrorism-index-powerbi) |
| 4 | [Bank of UK Customer Dashboard](#4-bank-of-uk-customer-dashboard) | Data visualization | Tableau | [04-bank-of-uk-tableau](04-bank-of-uk-tableau) |
| 5 | [Market Analysis Dashboard](#5-market-analysis-dashboard) | Business analytics | Power BI | [05-market-analysis-powerbi](05-market-analysis-powerbi) |
 
---
 
## 1. Mega-Hit Prediction (ML Zoomcamp midterm)
 
**What it is:** A machine learning project for the free [DataTalks.Club Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp). It predicts whether a song becomes a streaming "mega-hit", defined as being in the top 25% by stream count among the most streamed Spotify songs of 2023.
 
**Data:** [Most Streamed Spotify Songs 2023](https://www.kaggle.com/datasets/nelgiriyewithana/top-spotify-songs-2023) from Kaggle. 953 songs, cleaned down to 948 after removing a malformed value and duplicates.
 
**Approach:**
- Explored the data and tested which features relate to success.
- Tuned and compared four models: logistic regression, decision tree, random forest, and XGBoost.
- Compared three feature sets (music only, plus artist count and release month, plus release year) to find out *why* the models work.
- Built the final model with XGBoost.
- Served the model as a web service with Flask and gunicorn, packaged it in Docker, and ran it on a local Kubernetes cluster.
 
**Result:** Test ROC AUC of **0.89** (ROC AUC is a score from 0.5, a coin flip, to 1.0, perfect).
 
**The honest finding:** almost all of that score comes from the song's **release year**, because older songs have had more time to collect streams. Using only musical characteristics (tempo, danceability, energy, and so on), every model scored at chance level. I report this on purpose: the project shows what separates mega-hits in this dataset, and it is not a tool for predicting future hits.
 
**Skills shown:** exploratory data analysis, model tuning and validation, avoiding data leakage (playlist and chart counts were excluded because they are results of popularity, not causes), API design, containerization, Kubernetes deployment.
 
**Full code and write-up:** [github.com/dynill/ML-zoomcamp/tree/main/midterm-project](https://github.com/dynill/ML-zoomcamp/tree/main/midterm-project)
 
---
 
## 2. aIris: Wearable Night Vision Obstacle Detector (undergraduate thesis)
 
**Full title:** *aIris: A Wearable Outdoor Night Vision Obstacle Detection Device Using YOLO11 for the Visually Impaired*
 
**The problem:** Visually impaired people have a hard time moving around on their own, and it is hardest after dark. Most assistive tools don't detect obstacles well at night.
 
**What we built:** A wearable device that uses a night-vision camera and a Raspberry Pi 4B to spot obstacles in real time and describe them to the user through an earpiece. It works during the day and at night.
 
**How it works:**
1. **Camera:** a night-vision camera with an IR-CUT filter (a filter that switches between day and night modes) feeds live video to the Raspberry Pi.
2. **Detection:** a YOLO11 model, trained to recognize 12 kinds of common outdoor obstacles, finds objects in each frame. The classes are bicycle, bus, car, cat, dog, light, motorcycle, person, pothole, sign, tree, and truck.
3. **Audio feedback:** the device tells the user what it detected and on which side (left, front, or right) through an earpiece, for example "There's a car on your left."
 
**Training data:** a combined day-and-night image set of 6,281 images (3,211 daytime and 3,070 nighttime), grown to 15,043 images through augmentation (making altered copies of images so the model learns more varied examples). Four classes (light, sign, tree, truck) already had night images from the public FLIR thermal dataset. The other classes came from ordinary low-light photos, which we processed to look like night-vision images so all the data matched the camera's output.
 
**Results:**
 
| Condition | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Overall | 0.887 | 0.816 | 0.890 | 0.653 |
| Daytime | 0.901 | 0.867 | 0.922 | 0.724 |
| Nighttime | 0.787 | 0.743 | 0.788 | 0.526 |
 
*In plain terms:* **precision** is how often a detection is correct (0.887 means few false alarms); **recall** is how many real objects the model finds (0.816 means it finds about 82% of them); **mAP** is an overall accuracy score for finding and correctly locating objects, where 1.0 is perfect. The model is more accurate in daylight than at night, as expected, but still performs reasonably in the dark.
 
**My role:** Thesis leader on a team project. I made most of the key decisions, did most of the data preparation (collecting and curating the images, processing them, and augmenting them in Roboflow), deployed the system on the Raspberry Pi 4B, and built the physical device. I also helped train the model alongside my teammates.
 
**Skills shown:** leading a team project, building an image dataset from several sources, data curation, image preprocessing and augmentation (Roboflow), training and evaluating a YOLO11 model, deploying a model on low-power hardware (Raspberry Pi 4B), assembling the physical device.
 
**Files in this repository:** the trained model, the image preprocessing script, and the script that runs the device. See the [project folder](02-undergrad-thesis). The full thesis is not published because it contains private information; the summary above covers the key points. The training dataset is not included.
 
---
 
## 3. Global Terrorism Index Dashboard
 
**Tool:** Power BI
 
**Data:** Global Terrorism Index 2023 report by the [Institute for Economics & Peace](https://www.economicsandpeace.org/), covering 163 countries across 2012–2022. It tracks rank, score, incidents, fatalities, injuries, and hostages.
 
**What it shows:** An interactive, four-page report with a world map, a donut chart, a trend line, KPI cards, and filters. It includes navigation buttons and a Q&A visual that lets viewers ask questions in plain English.
 
**Skills shown:** combining 11 yearly tables into one model, data cleaning in Power Query, interactive filters and slicers, report navigation design.
 
**Key insights:**
- Iraq and Afghanistan rank worst overall (average ranks of 1.8 and 2.2; a lower rank means a higher terrorism impact). Iraq has the most fatalities (21,286), incidents (11,183), and injuries (38,381) in the data, and Afghanistan has the most hostages (4,101).
- Injuries fell from about 17,000–19,000 a year in 2012–2013 to about 6,000 in 2022, and fatalities also declined over the decade.
- Hostage numbers were low for most of the decade but spiked to about 9,500 around 2019 before dropping sharply.
 
**Files:** [`global_terrorism_index.pbix`](03-global-terrorism-index-powerbi) (open with the free Power BI Desktop) and [screenshots](03-global-terrorism-index-powerbi/screenshots).
 
![Global Terrorism Index dashboard](03-global-terrorism-index-powerbi/screenshots/main.jpg)
 
![Q&A and country table](03-global-terrorism-index-powerbi/screenshots/qa-and-country-table.jpg)
 
---
 
## 4. Bank of UK Customer Dashboard
 
**Tool:** Tableau
 
**Data:** Public customer dataset from Kaggle. It has 4,014 customers, with age, gender, region, job classification, join date, and account balance. The workbook includes a copy of this data.
 
**What it shows:** Customer segmentation across regions, age groups, balance groups, and job types. It is built from 13 worksheets (bar, line, map, pie, tree map, scatter, radar, and quadrant charts), arranged into 5 dashboards and 2 Tableau stories. The main story has four steps: customer segmentation and growth opportunities, insights by region, demographics and account balances, and insights by job classification.
 
**Skills shown:** data cleaning using Python, parameters that let viewers change the age and customer filters, calculated fields, binning (age and balance groups), a quadrant analysis, a radar chart, and storytelling with Tableau stories.
 
**Key insights:**
- **Where customers are:** England has the most customers (2,159), followed by Scotland (1,124), Wales (520), and Northern Ireland (211).
- **Balances** are similar across regions at about 39K–40K, except Wales, which is highest at about 42K. They barely differ by job type either, and age and balance show no meaningful relationship across customers.
- **Ages differ more than balances.** Northern Ireland has the youngest customers (average age about 30) and Scotland the oldest (about 49), with England and Wales around 35. The overall average age is about 39.
- **Job types:** white-collar workers are the largest group (1,955 of 4,014, versus 1,049 blue-collar and 1,010 other) and are younger on average (about 35 versus about 42).
- **Growth in 2015:** every customer in the data joined in 2015, and monthly sign-ups rose for all three job types, from about 40 a month in January to about 540 in December. White-collar sign-ups grew the most, from 18 in January to 258 in December.
 
**Possible takeaways:**
- Northern Ireland has only about 5% of customers and the youngest customer base, which may make it a growth opportunity.
- The faster growth in white-collar sign-ups may reflect a targeted acquisition effort that year, though the data alone can't confirm that.
- Customer surveys and competitor analysis would be good next steps to explain why these differences exist.
 
**Files:** [`bank_of_uk_dashboard.twbx`](04-bank-of-uk-tableau) (open with the free [Tableau Public](https://public.tableau.com/) app; it includes a copy of the Kaggle data) and [screenshots](04-bank-of-uk-tableau/screenshots) of all four story steps.
 
![Customer segmentation and growth opportunities](04-bank-of-uk-tableau/screenshots/1-customer-segmentation.png)
 
![Insights by region](04-bank-of-uk-tableau/screenshots/2-insights-by-region.png)
 
---
 
## 5. Market Analysis Dashboard
 
**Tool:** Power BI
 
**Context:** Built from a sample dataset provided as part of a job interview exercise. The task: analyze one month (November) of a client's TV advertising, explain what happened, forecast ahead, and recommend how to grow revenue while protecting profit.
 
**Key terms:** *ROAS* (return on ad spend) is revenue divided by ad cost. *pROAS* is profit divided by ad cost, which shows whether extra revenue is actually turning into profit.
 
**Data:** 606 records of television media airings, including air date, station, program, time of day, audience size, phone orders, and phone revenue, plus a calendar table for time analysis.
 
**What it shows:** A five-page report:
1. **Executive Summary:** KPI cards, weekly ROAS and pROAS, and weekly ad cost versus revenue.
2. **Performance Analysis:** profit by program, ad cost versus revenue, audience versus revenue, and ROAS by station, day, and time of day.
3. **Forecast:** revenue and profit forecasts with confidence bands, plus the ad spend trend.
4. **Daily and weekly trends:** line charts of ROAS, pROAS, ad cost, and revenue.
5. **Weekly profit and ad cost:** a bar chart, a scatter plot by program, and a detail table.
 
All pages share a month filter.
 
**Skills shown:** data modeling with a custom calendar table, time-series charts and forecasting, KPI design for an executive audience, scatter analysis of performance, and turning a business question into a clear recommendation.
 
**Key insights:**
- **Method choice:** I reported November only. Instead of full Monday–Sunday weeks, Week 1 is Nov 1–3 and Week 5 is Nov 25–30, so no activity from other months is counted.
- **Results improved through the month.** ROAS rose from 1.33 in Week 1 to a peak of 2.71 in Week 4, and pROAS rose from 0.01 to 0.99. Both dipped in Week 5 (1.96 and 0.45) but stayed above where the month started.
- **Rising ad spend paid off.** Weekly spend grew from about $10.4K to about $43K, and revenue grew with it, peaking at about $115K in Week 4.
- **Where to put the budget.** The Prime Access and Overnight time slots had the highest ROAS. I recommended shifting spend toward consistently strong placements, cutting those that underperform, and tracking pROAS alongside ROAS.
- **Spend and audience size don't guarantee results.** Some cheap airings performed well and some expensive ones didn't, and bigger audiences didn't always mean more revenue, which suggests program choice and audience quality matter more.
- **Forecast caveat:** one month of data is a thin basis for a long-range forecast, because TV advertising shifts with seasons, promotions, and spend. I treated the forecast as a rough estimate and would want a full year of history.
 
**Files:** [screenshots](05-market-analysis-powerbi/screenshots) *(the report file and source data are not published)*.
 
![Market Analysis executive summary](05-market-analysis-powerbi/screenshots/executive-summary.jpg)
 
![Market Analysis performance analysis](05-market-analysis-powerbi/screenshots/performance-analysis.jpg)
 
---
 
## 6. Automated Weekly Ads Reporting Dashboard
 
**What it is:** A weekly reporting dashboard I built with Claude Code for my team at a previous job. It pulls Google Ads and Google Merchant Center data through MCP connections and API access, then compares each client's last full week with the week before.
 
**What it does:**
- Shows each client's headline numbers (spend, purchases, conversion value, ROAS, and CPA) with color-coded improvement, decline, and watch labels. For cost measures, lower is better, and the colors account for that.
- Writes a plain-language summary of the week's biggest wins and drops, with a likely explanation for unusual changes (for example, a conversion tag that may have stopped firing).
- Counts open high-priority issues per client, lists the accounts that need attention, and includes a data freshness check.
- Is read-only: it never changes anything in the ad accounts.
- Is published to a hosted site from a GitHub repository, where a CLAUDE.md file tells Claude Code how to build and publish each report.
 
**Skills shown:** Claude Code, MCP, Google Ads and Merchant Center APIs, KPI design, automated reporting.
 
**Not published:** The code and screenshots contain client data, so they are not included here.
 
---
 
## How to view the dashboards
 
- Each dashboard project folder has screenshots.
- The Global Terrorism Index report can be downloaded and opened with [Power BI Desktop](https://powerbi.microsoft.com/desktop/) (free, Windows only).
- The Bank of UK workbook can be downloaded and opened with [Tableau Public](https://public.tableau.com/) (free).
 
## Repository structure
 
```
portfolio/
├── 02-undergrad-thesis/
├── 03-global-terrorism-index-powerbi/
├── 04-bank-of-uk-tableau/
└── 05-market-analysis-powerbi/
```
 
The ML Zoomcamp midterm project (project 1) lives in its own repository, [dynill/ML-zoomcamp](https://github.com/dynill/ML-zoomcamp/tree/main/midterm-project), so it has no folder here.
 
*Last updated: December 2026*
