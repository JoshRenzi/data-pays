# Data Dollars: Analyzing Salary Trends in Data Science and Machine Learning Roles
Josh Renzi

## Introduction

With the increasing demand for data science and machine learning
professionals due to the rapid development and integration of AI
technologies across various industries, salary trends in these fields
are ever-changing and can vary significantly based on factors such as
experience, location, and company size. I wanted to analyze these
factors plus more and provide insights into the current salary landscape
for data science and machine learning roles.

## Data

Importing the necessary libraries and loading the dataset for initial
analysis.

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

``` python
salaries = pd.read_csv("salaries.csv")

salaries.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | work_year | experience_level | employment_type | job_title | salary | salary_currency | salary_in_usd | employee_residence | remote_ratio | company_location | company_size |
|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 2025 | EX | FT | Head of Data | 348516 | USD | 348516 | US | 0 | US | M |
| 1 | 2025 | EX | FT | Head of Data | 232344 | USD | 232344 | US | 0 | US | M |
| 2 | 2025 | SE | FT | Data Scientist | 145400 | USD | 145400 | US | 0 | US | M |
| 3 | 2025 | SE | FT | Data Scientist | 81600 | USD | 81600 | US | 0 | US | M |
| 4 | 2025 | MI | FT | Engineer | 160000 | USD | 160000 | US | 100 | US | M |

</div>

``` python
salaries.info()
```

    <class 'pandas.DataFrame'>
    RangeIndex: 151445 entries, 0 to 151444
    Data columns (total 11 columns):
     #   Column              Non-Null Count   Dtype
    ---  ------              --------------   -----
     0   work_year           151445 non-null  int64
     1   experience_level    151445 non-null  str  
     2   employment_type     151445 non-null  str  
     3   job_title           151445 non-null  str  
     4   salary              151445 non-null  int64
     5   salary_currency     151445 non-null  str  
     6   salary_in_usd       151445 non-null  int64
     7   employee_residence  151445 non-null  str  
     8   remote_ratio        151445 non-null  int64
     9   company_location    151445 non-null  str  
     10  company_size        151445 non-null  str  
    dtypes: int64(4), str(7)
    memory usage: 12.7 MB

``` python
salaries.shape
```

    (151445, 11)

``` python
salaries.isna().sum()

salaries.duplicated().sum()
```

    np.int64(79532)

``` python
salaries.describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | work_year     | salary       | salary_in_usd | remote_ratio  |
|-------|---------------|--------------|---------------|---------------|
| count | 151445.000000 | 1.514450e+05 | 151445.000000 | 151445.000000 |
| mean  | 2024.435313   | 1.628380e+05 | 157527.458411 | 20.938625     |
| std   | 0.671842      | 2.080124e+05 | 74150.772377  | 40.620393     |
| min   | 2020.000000   | 1.400000e+04 | 15000.000000  | 0.000000      |
| 25%   | 2024.000000   | 1.060000e+05 | 105800.000000 | 0.000000      |
| 50%   | 2025.000000   | 1.470000e+05 | 146100.000000 | 0.000000      |
| 75%   | 2025.000000   | 1.990000e+05 | 198000.000000 | 0.000000      |
| max   | 2025.000000   | 3.040000e+07 | 800000.000000 | 100.000000    |

</div>

``` python
salaries.nunique()
```

    work_year                 6
    experience_level          4
    employment_type           4
    job_title               422
    salary                12308
    salary_currency          26
    salary_in_usd         13580
    employee_residence      104
    remote_ratio              3
    company_location         97
    company_size              3
    dtype: int64

## Methods

### Data Transformation

Adding easier to understand data entries for analysis and visualization
later on.

``` python
salaries["experience_level"] = salaries["experience_level"].replace({
    "EN": "Entry", 
    "MI": "Mid", 
    "SE": "Senior", 
    "EX": "Executive"}
)
```

``` python
salaries["company_size"] = salaries["company_size"].replace({
    "S": "Small", 
    "M": "Medium", 
    "L": "Large"}
)
```

``` python
salaries["remote_ratio"] = salaries["remote_ratio"].replace({
    0: "In-Person", 
    50: "Hybrid", 
    100: "Remote"}
)
```

``` python
salaries["employment_type"] = salaries["employment_type"].replace({
    "FT": "Full-Time", 
    "PT": "Part-Time", 
    "CT": "Contract", 
    "FL": "Freelance"}
)
```

Verifying the changes made to the dataset.

``` python
salaries.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | work_year | experience_level | employment_type | job_title | salary | salary_currency | salary_in_usd | employee_residence | remote_ratio | company_location | company_size |
|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | 2025 | Executive | Full-Time | Head of Data | 348516 | USD | 348516 | US | In-Person | US | Medium |
| 1 | 2025 | Executive | Full-Time | Head of Data | 232344 | USD | 232344 | US | In-Person | US | Medium |
| 2 | 2025 | Senior | Full-Time | Data Scientist | 145400 | USD | 145400 | US | In-Person | US | Medium |
| 3 | 2025 | Senior | Full-Time | Data Scientist | 81600 | USD | 81600 | US | In-Person | US | Medium |
| 4 | 2025 | Mid | Full-Time | Engineer | 160000 | USD | 160000 | US | Remote | US | Medium |

</div>

## Results

Creating an inital visualization to see how the salaries are distributed
across the dataset.

``` python
sns.histplot(data = salaries, x = 'salary_in_usd', bins = 50)

plt.title("Distribution of Data Science and Machine Learning Salaries")
plt.xlabel("Annual Salary (USD)")
plt.ylabel("Frequency")
plt.show()
```

![](readme_files/figure-commonmark/cell-14-output-1.png)

Focusiing just on five major job titles related to data science and
machine learning.

``` python
salary_subset = salaries[salaries["job_title"].isin([
    "Data Scientist",
    "Data Analyst",
    "Data Engineer",
    "Machine Learning Engineer",
    "Software Engineer"
])]

salary_subset.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | work_year | experience_level | employment_type | job_title | salary | salary_currency | salary_in_usd | employee_residence | remote_ratio | company_location | company_size |
|----|----|----|----|----|----|----|----|----|----|----|----|
| 2 | 2025 | Senior | Full-Time | Data Scientist | 145400 | USD | 145400 | US | In-Person | US | Medium |
| 3 | 2025 | Senior | Full-Time | Data Scientist | 81600 | USD | 81600 | US | In-Person | US | Medium |
| 30 | 2025 | Senior | Full-Time | Data Engineer | 200000 | USD | 200000 | US | Remote | US | Medium |
| 31 | 2025 | Senior | Full-Time | Data Engineer | 106200 | USD | 106200 | US | Remote | US | Medium |
| 32 | 2025 | Senior | Full-Time | Data Engineer | 195300 | USD | 195300 | US | In-Person | US | Medium |

</div>

Calculating the mean and median salaries for each job title in the
subset.

``` python
salary_summary = salary_subset.groupby("job_title")["salary_in_usd"].agg(["mean", "median", "count"]).sort_values("median", ascending = False)

salary_summary
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                           | mean          | median   | count |
|---------------------------|---------------|----------|-------|
| job_title                 |               |          |       |
| Machine Learning Engineer | 198706.874311 | 189000.0 | 8887  |
| Software Engineer         | 190121.583314 | 180000.0 | 16948 |
| Data Scientist            | 156883.076743 | 150000.0 | 18751 |
| Data Engineer             | 147425.854452 | 140000.0 | 16352 |
| Data Analyst              | 105169.044706 | 99000.0  | 13779 |

</div>

Calculating the median salary for each job title based on experience
level to see how experience impacts salary.

``` python
experience_summary = salary_subset.groupby(["job_title", "experience_level"])["salary_in_usd"].median().unstack()

experience_summary
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| experience_level          | Entry    | Executive | Mid      | Senior   |
|---------------------------|----------|-----------|----------|----------|
| job_title                 |          |           |          |          |
| Data Analyst              | 81453.0  | 114420.0  | 90000.0  | 119555.0 |
| Data Engineer             | 81000.0  | 194500.0  | 120000.0 | 153000.0 |
| Data Scientist            | 96428.0  | 189370.0  | 128000.0 | 160000.0 |
| Machine Learning Engineer | 139650.0 | 220000.0  | 165000.0 | 198200.0 |
| Software Engineer         | 115200.0 | 230000.0  | 160000.0 | 190000.0 |

</div>

Adding a new column to the experience summary dataframe to calculate the
percentage growth in salary from entry-level to senior-level positions
for each job position.

``` python
experience_summary["salary_growth_pct"] = ((experience_summary["Senior"] - experience_summary["Entry"]) / experience_summary["Entry"]) * 100

experience_summary.sort_values("salary_growth_pct", ascending = False)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| experience_level | Entry | Executive | Mid | Senior | salary_growth_pct |
|----|----|----|----|----|----|
| job_title |  |  |  |  |  |
| Data Engineer | 81000.0 | 194500.0 | 120000.0 | 153000.0 | 88.888889 |
| Data Scientist | 96428.0 | 189370.0 | 128000.0 | 160000.0 | 65.926909 |
| Software Engineer | 115200.0 | 230000.0 | 160000.0 | 190000.0 | 64.930556 |
| Data Analyst | 81453.0 | 114420.0 | 90000.0 | 119555.0 | 46.777896 |
| Machine Learning Engineer | 139650.0 | 220000.0 | 165000.0 | 198200.0 | 41.926244 |

</div>

Has the gap between a traditional data science role and a machine
learning role changed over time? To answer this question, we can analyze
the median salaries for Data Scientists and Machine Learning Engineers
over the years.

``` python
ai_subset = salary_subset[salary_subset["job_title"].isin(["Machine Learning Engineer", "Data Scientist"])]

yearly_summary = ai_subset.groupby(["work_year", "job_title"])["salary_in_usd"].median().unstack()

yearly_summary
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| job_title | Data Scientist | Machine Learning Engineer |
|-----------|----------------|---------------------------|
| work_year |                |                           |
| 2020      | 76958.0        | 138000.0                  |
| 2021      | 88654.0        | 75682.0                   |
| 2022      | 141525.0       | 148800.0                  |
| 2023      | 160000.0       | 186377.0                  |
| 2024      | 151210.0       | 189000.0                  |
| 2025      | 148000.0       | 190000.0                  |

</div>

Adding a column to yearly summary called “salary_gap” to calculate the
difference in median salaries between Machine Learning Engineers and
Data Scientists for each year.

``` python
yearly_summary["salary_gap"] = yearly_summary["Machine Learning Engineer"] - yearly_summary["Data Scientist"]

yearly_summary
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| job_title | Data Scientist | Machine Learning Engineer | salary_gap |
|-----------|----------------|---------------------------|------------|
| work_year |                |                           |            |
| 2020      | 76958.0        | 138000.0                  | 61042.0    |
| 2021      | 88654.0        | 75682.0                   | -12972.0   |
| 2022      | 141525.0       | 148800.0                  | 7275.0     |
| 2023      | 160000.0       | 186377.0                  | 26377.0    |
| 2024      | 151210.0       | 189000.0                  | 37790.0    |
| 2025      | 148000.0       | 190000.0                  | 42000.0    |

</div>

A visualization of the salary gap between Machine Learning Engineers and
Data Scientists over the years.

``` python
sns.lineplot(data = yearly_summary, x = 'work_year', y = 'salary_gap', marker = 'o')

plt.title("Salary Gap Between ML Engineers and Data Scientists")
plt.xlabel("Year")
plt.ylabel("Difference in Median Salary (USD)")
plt.show()
```

![](readme_files/figure-commonmark/cell-21-output-1.png)

We can see that there is a big drop from 2020 to 2021 in the graph this
is most likely due to the small sample size of machine learning
engineers in 2020. The salary gap has been increasing since 2021, which
could be due to the increasing demand for machine learning engineers as
AI technologies continue to advance and become more integrated into
various industries and these roles demand more compensation as a result.

making a subset of the data to focus on senior-level positions to
analyze how salaries vary by country and job title.

``` python
country_subset = salary_subset[salary_subset["experience_level"] == "Senior"]
```

further filtering the country subset to only include countries with at
least 30 senior-level employees so that small sample size don’t skew the
results.

``` python
country_summary = country_subset.groupby(["employee_residence", "job_title"])["salary_in_usd"].agg(["median", "count"]).reset_index()

country_summary = country_summary[country_summary["count"] >= 30]

country_summary
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | employee_residence | job_title                 | median   | count |
|-----|--------------------|---------------------------|----------|-------|
| 12  | AU                 | Data Engineer             | 138510.0 | 34    |
| 28  | CA                 | Data Analyst              | 105000.0 | 211   |
| 29  | CA                 | Data Engineer             | 132000.0 | 340   |
| 30  | CA                 | Data Scientist            | 150000.0 | 404   |
| 31  | CA                 | Machine Learning Engineer | 167400.0 | 248   |
| 32  | CA                 | Software Engineer         | 156900.0 | 386   |
| 47  | DE                 | Data Engineer             | 102428.0 | 40    |
| 59  | ES                 | Data Scientist            | 47280.0  | 56    |
| 67  | FR                 | Data Engineer             | 53683.5  | 38    |
| 68  | FR                 | Data Scientist            | 73684.0  | 31    |
| 71  | GB                 | Data Analyst              | 79981.0  | 193   |
| 72  | GB                 | Data Engineer             | 87500.0  | 250   |
| 73  | GB                 | Data Scientist            | 88750.0  | 208   |
| 74  | GB                 | Machine Learning Engineer | 153125.0 | 78    |
| 75  | GB                 | Software Engineer         | 123750.0 | 96    |
| 98  | LT                 | Data Analyst              | 50526.0  | 30    |
| 99  | LT                 | Data Engineer             | 67634.5  | 36    |
| 100 | LT                 | Data Scientist            | 63578.5  | 36    |
| 125 | PL                 | Data Engineer             | 67518.0  | 31    |
| 152 | US                 | Data Analyst              | 120600.0 | 5219  |
| 153 | US                 | Data Engineer             | 160000.0 | 8915  |
| 154 | US                 | Data Scientist            | 163116.0 | 10946 |
| 155 | US                 | Machine Learning Engineer | 200000.0 | 5905  |
| 156 | US                 | Software Engineer         | 193200.0 | 11016 |

</div>

pivoted the dataframe to create a heatmap that shows the median salaries
for each job title by country.

``` python
country_pivot = country_summary.pivot(index = "employee_residence", columns = "job_title", values = "median").dropna()

country_pivot
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| job_title | Data Analyst | Data Engineer | Data Scientist | Machine Learning Engineer | Software Engineer |
|----|----|----|----|----|----|
| employee_residence |  |  |  |  |  |
| CA | 105000.0 | 132000.0 | 150000.0 | 167400.0 | 156900.0 |
| GB | 79981.0 | 87500.0 | 88750.0 | 153125.0 | 123750.0 |
| US | 120600.0 | 160000.0 | 163116.0 | 200000.0 | 193200.0 |

</div>

``` python
sns.heatmap(data = country_pivot, annot = True, fmt = ",.0f", cmap = "Reds")

plt.title("Median Senior Level Salaries by Country and Job Title")
plt.xlabel("Job Title")
plt.ylabel("Country")
plt.show()
```

![](readme_files/figure-commonmark/cell-25-output-1.png)

creating a subset of the data to focus on senior-level positions in the
United States to analyze how salaries vary by job title and company
size.

``` python
company_subset = salary_subset[salary_subset["experience_level"] == "Senior"]

company_subset = company_subset[company_subset["employee_residence"] == "US"]
```

creating a summary dataframe to be used for visualization of median
salaries by job title and company size in the United States.

``` python
company_summary = company_subset.groupby(["job_title", "company_size"])["salary_in_usd"].median().reset_index()

company_summary
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | job_title                 | company_size | salary_in_usd |
|-----|---------------------------|--------------|---------------|
| 0   | Data Analyst              | Large        | 141500.0      |
| 1   | Data Analyst              | Medium       | 120750.0      |
| 2   | Data Analyst              | Small        | 110000.0      |
| 3   | Data Engineer             | Large        | 154600.0      |
| 4   | Data Engineer             | Medium       | 160000.0      |
| 5   | Data Engineer             | Small        | 115000.0      |
| 6   | Data Scientist            | Large        | 160000.0      |
| 7   | Data Scientist            | Medium       | 163200.0      |
| 8   | Data Scientist            | Small        | 142000.0      |
| 9   | Machine Learning Engineer | Large        | 185000.0      |
| 10  | Machine Learning Engineer | Medium       | 200000.0      |
| 11  | Machine Learning Engineer | Small        | 169230.0      |
| 12  | Software Engineer         | Large        | 175650.0      |
| 13  | Software Engineer         | Medium       | 193200.0      |

</div>

``` python
sns.barplot(data = company_summary, x = 'salary_in_usd', y = 'job_title', hue = 'company_size')

plt.title("Median Salary by Company Size and Job Title")
plt.xlabel("Median Salary (USD)")
plt.ylabel("Job Title")
plt.legend(title = "Company Size")
plt.show()
```

![](readme_files/figure-commonmark/cell-28-output-1.png)

Fitting a linear regression model to predict salaries based on job
title, experience level, company size, and employee residence.

``` python
import statsmodels.formula.api as smf

model_subset = salary_subset[salary_subset["employee_residence"].isin(["US", "CA", "GB"])]

model = smf.ols('salary_in_usd ~ job_title + experience_level + company_size + employee_residence', data = model_subset).fit()

model.summary()
```

|                   |                  |                     |             |
|-------------------|------------------|---------------------|-------------|
| Dep. Variable:    | salary_in_usd    | R-squared:          | 0.269       |
| Model:            | OLS              | Adj. R-squared:     | 0.269       |
| Method:           | Least Squares    | F-statistic:        | 2399\.      |
| Date:             | Tue, 01 Dec 2026 | Prob (F-statistic): | 0.00        |
| Time:             | 23:14:48         | Log-Likelihood:     | -8.9203e+05 |
| No. Observations: | 71758            | AIC:                | 1.784e+06   |
| Df Residuals:     | 71746            | BIC:                | 1.784e+06   |
| Df Model:         | 11               |                     |             |
| Covariance Type:  | nonrobust        |                     |             |

OLS Regression Results {.simpletable quarto-postprocess="true"}

|  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|
|  | coef | std err | t | P\>\|t\| | \[0.025 | 0.975\] |
| Intercept | 6.53e+04 | 2400.116 | 27.208 | 0.000 | 6.06e+04 | 7e+04 |
| job_title\[T.Data Engineer\] | 3.088e+04 | 776.810 | 39.757 | 0.000 | 2.94e+04 | 3.24e+04 |
| job_title\[T.Data Scientist\] | 3.947e+04 | 751.785 | 52.505 | 0.000 | 3.8e+04 | 4.09e+04 |
| job_title\[T.Machine Learning Engineer\] | 7.862e+04 | 886.502 | 88.684 | 0.000 | 7.69e+04 | 8.04e+04 |
| job_title\[T.Software Engineer\] | 6.9e+04 | 763.984 | 90.315 | 0.000 | 6.75e+04 | 7.05e+04 |
| experience_level\[T.Executive\] | 7.443e+04 | 1947.393 | 38.218 | 0.000 | 7.06e+04 | 7.82e+04 |
| experience_level\[T.Mid\] | 1.513e+04 | 920.342 | 16.442 | 0.000 | 1.33e+04 | 1.69e+04 |
| experience_level\[T.Senior\] | 4.438e+04 | 861.181 | 51.531 | 0.000 | 4.27e+04 | 4.61e+04 |
| company_size\[T.Medium\] | -2797.6583 | 1987.264 | -1.408 | 0.159 | -6692.689 | 1097.373 |
| company_size\[T.Small\] | -4.444e+04 | 9154.408 | -4.854 | 0.000 | -6.24e+04 | -2.65e+04 |
| employee_residence\[T.GB\] | -2.713e+04 | 1773.729 | -15.293 | 0.000 | -3.06e+04 | -2.36e+04 |
| employee_residence\[T.US\] | 2.628e+04 | 1186.485 | 22.153 | 0.000 | 2.4e+04 | 2.86e+04 |

|                |           |                   |            |
|----------------|-----------|-------------------|------------|
| Omnibus:       | 28222.770 | Durbin-Watson:    | 2.147      |
| Prob(Omnibus): | 0.000     | Jarque-Bera (JB): | 254814.566 |
| Skew:          | 1.647     | Prob(JB):         | 0.00       |
| Kurtosis:      | 11.624    | Cond. No.         | 76.1       |

<br/><br/>Notes:<br/>[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.

## Discussion

Overall, I found that Machine Learning Engineers tend to have the
highest salaries, while Data Engineers see the largest percentage
difference in salary between entry-level and senior-level positions. I
thought it was interesting to see how the salary gap between Machine
Learning Engineers and Data Scientists has continued to grow since 2021,
which could be due to the increasing demand for AI technologies. I was
also surprised to find that larger companies don’t necessarily pay more
than medium-sized companies. One limitation of this analysis is that the
majority of the data is from the United States, which could skew some of
the results. Additionally, my regression model only explained 26.9% of
the variation in salaries, meaning there are likely many other factors
that influence salaries that weren’t accounted for in this analysis.
