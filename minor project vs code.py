import numpy as np
import pandas as pd

# ============================================================
# TRAFFIC ACCIDENT DATA ANALYSIS
# Using ONLY NumPy and Pandas
# ============================================================

df=pd.read_csv('traffic-accident-compressed.zip")
df = pd.read_csv(r"C:\Users\Abhishek Sharma\OneDrive\Desktop\traffic_accidents.csv")

print("\n========== ORIGINAL DATA ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)


# ============================================================
# 2. BASIC INFORMATION
# ============================================================

print("\n========== DATA INFORMATION ==========")
print(df.info())

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))


# ============================================================
# 3. CHECK MISSING VALUES
# ============================================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


# ============================================================
# 4. REMOVE DUPLICATES
# ============================================================

print("\n========== DUPLICATES ==========")
print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))


# ============================================================
# 5. HANDLE MISSING VALUES
# ============================================================

# Fill categorical columns with Unknown
categorical_columns = [
    "Location",
    "Weather",
    "Road_Condition",
    "Vehicle_Type",
    "Accident_Cause",
    "Severity"
]

for column in categorical_columns:
    if column in df.columns:
        df[column] = df[column].fillna("Unknown")


# Fill numerical columns with median
numerical_columns = [
    "Speed_Limit",
    "Number_of_Vehicles",
    "Casualties",
    "Fatalities"
]

for column in numerical_columns:
    if column in df.columns:
        df[column] = df[column].fillna(df[column].median())


# ============================================================
# 6. DATE AND TIME CONVERSION
# ============================================================

if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

if "Time" in df.columns:
    df["Time"] = pd.to_datetime(
        df["Time"],
        format="%H:%M",
        errors="coerce"
    )


# ============================================================
# 7. NUMPY STATISTICAL ANALYSIS
# ============================================================

if "Casualties" in df.columns:

    casualties = df["Casualties"].dropna().to_numpy()

    print("\n========== NUMPY CASUALTY ANALYSIS ==========")

    print("Mean:", np.mean(casualties))
    print("Median:", np.median(casualties))
    print("Minimum:", np.min(casualties))
    print("Maximum:", np.max(casualties))
    print("Standard Deviation:", np.std(casualties))

    print("Q1:", np.percentile(casualties, 25))
    print("Q3:", np.percentile(casualties, 75))


if "Fatalities" in df.columns:

    fatalities = df["Fatalities"].dropna().to_numpy()

    print("\n========== NUMPY FATALITY ANALYSIS ==========")

    print("Total Fatalities:", np.sum(fatalities))
    print("Average Fatalities:", np.mean(fatalities))
    print("Maximum Fatalities:", np.max(fatalities))


# ============================================================
# 8. TOTAL ACCIDENTS
# ============================================================

print("\n========== ACCIDENT SUMMARY ==========")

if "Accident_ID" in df.columns:
    total_accidents = df["Accident_ID"].nunique()
else:
    total_accidents = len(df)

print("Total Accidents:", total_accidents)


# ============================================================
# 9. TOTAL CASUALTIES
# ============================================================

if "Casualties" in df.columns:
    print("Total Casualties:", df["Casualties"].sum())


# ============================================================
# 10. TOTAL FATALITIES
# ============================================================

if "Fatalities" in df.columns:
    print("Total Fatalities:", df["Fatalities"].sum())


# ============================================================
# 11. SEVERITY ANALYSIS
# ============================================================

if "Severity" in df.columns:

    print("\n========== ACCIDENTS BY SEVERITY ==========")

    severity_count = df["Severity"].value_counts()

    print(severity_count)

    print("\nSeverity Percentage:")
    print(
        df["Severity"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


# ============================================================
# 12. LOCATION ANALYSIS
# ============================================================

if "Location" in df.columns:

    print("\n========== TOP ACCIDENT LOCATIONS ==========")

    location_count = (
        df["Location"]
        .value_counts()
        .head(10)
    )

    print(location_count)


# ============================================================
# 13. WEATHER ANALYSIS
# ============================================================

if "Weather" in df.columns:

    print("\n========== ACCIDENTS BY WEATHER ==========")

    weather_count = df["Weather"].value_counts()

    print(weather_count)


# ============================================================
# 14. ROAD CONDITION ANALYSIS
# ============================================================

if "Road_Condition" in df.columns:

    print("\n========== ACCIDENTS BY ROAD CONDITION ==========")

    road_count = df["Road_Condition"].value_counts()

    print(road_count)


# ============================================================
# 15. VEHICLE TYPE ANALYSIS
# ============================================================

if "Vehicle_Type" in df.columns:

    print("\n========== ACCIDENTS BY VEHICLE TYPE ==========")

    vehicle_count = df["Vehicle_Type"].value_counts()

    print(vehicle_count)


# ============================================================
# 16. ACCIDENT CAUSE ANALYSIS
# ============================================================

if "Accident_Cause" in df.columns:

    print("\n========== TOP ACCIDENT CAUSES ==========")

    cause_count = (
        df["Accident_Cause"]
        .value_counts()
        .head(10)
    )

    print(cause_count)


# ============================================================
# 17. MONTH-WISE ANALYSIS
# ============================================================

if "Date" in df.columns:

    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.month_name()

    print("\n========== MONTH-WISE ACCIDENTS ==========")

    month_analysis = (
        df.groupby(["Month", "Month_Name"])
        .size()
        .sort_index()
    )

    print(month_analysis)


# ============================================================
# 18. DAY-WISE ANALYSIS
# ============================================================

if "Date" in df.columns:

    df["Day"] = df["Date"].dt.day
    df["Day_Name"] = df["Date"].dt.day_name()

    print("\n========== DAY-WISE ACCIDENTS ==========")

    day_analysis = (
        df["Day_Name"]
        .value_counts()
    )

    print(day_analysis)


# ============================================================
# 19. TIME ANALYSIS
# ============================================================

if "Time" in df.columns:

    df["Hour"] = df["Time"].dt.hour

    print("\n========== ACCIDENTS BY HOUR ==========")

    hour_analysis = (
        df["Hour"]
        .value_counts()
        .sort_index()
    )

    print(hour_analysis)


# ============================================================
# 20. TIME PERIOD ANALYSIS
# ============================================================

if "Hour" in df.columns:

    df["Time_Period"] = np.select(
        [
            df["Hour"] < 6,
            df["Hour"] < 12,
            df["Hour"] < 18,
            df["Hour"] >= 18
        ],
        [
            "Night",
            "Morning",
            "Afternoon",
            "Evening"
        ],
        default="Unknown"
    )

    print("\n========== ACCIDENTS BY TIME PERIOD ==========")

    print(df["Time_Period"].value_counts())


# ============================================================
# 21. AVERAGE SPEED LIMIT
# ============================================================

if "Speed_Limit" in df.columns:

    print("\n========== SPEED ANALYSIS ==========")

    print(
        "Average Speed Limit:",
        df["Speed_Limit"].mean()
    )

    print(
        "Maximum Speed Limit:",
        df["Speed_Limit"].max()
    )

    print(
        "Minimum Speed Limit:",
        df["Speed_Limit"].min()
    )


# ============================================================
# 22. NUMBER OF VEHICLES ANALYSIS
# ============================================================

if "Number_of_Vehicles" in df.columns:

    print("\n========== VEHICLE COUNT ANALYSIS ==========")

    print(
        "Average Vehicles:",
        df["Number_of_Vehicles"].mean()
    )

    print(
        "Maximum Vehicles:",
        df["Number_of_Vehicles"].max()
    )

    print(
        "Total Vehicles Involved:",
        df["Number_of_Vehicles"].sum()
    )


# ============================================================
# 23. GROUPBY ANALYSIS
# ============================================================

if "Weather" in df.columns and "Severity" in df.columns:

    print("\n========== WEATHER VS SEVERITY ==========")

    weather_severity = pd.crosstab(
        df["Weather"],
        df["Severity"]
    )

    print(weather_severity)


# ============================================================
# 24. ROAD CONDITION VS SEVERITY
# ============================================================

if "Road_Condition" in df.columns and "Severity" in df.columns:

    print("\n========== ROAD CONDITION VS SEVERITY ==========")

    road_severity = pd.crosstab(
        df["Road_Condition"],
        df["Severity"]
    )

    print(road_severity)


# ============================================================
# 25. VEHICLE TYPE VS SEVERITY
# ============================================================

if "Vehicle_Type" in df.columns and "Severity" in df.columns:

    print("\n========== VEHICLE TYPE VS SEVERITY ==========")

    vehicle_severity = pd.crosstab(
        df["Vehicle_Type"],
        df["Severity"]
    )

    print(vehicle_severity)


# ============================================================
# 26. LOCATION VS ACCIDENTS
# ============================================================

if "Location" in df.columns:

    location_summary = (
        df.groupby("Location")
        .agg(
            Accidents=("Location", "size"),
            Casualties=("Casualties", "sum"),
            Fatalities=("Fatalities", "sum")
        )
        .sort_values(
            "Accidents",
            ascending=False
        )
    )

    print("\n========== LOCATION SUMMARY ==========")
    print(location_summary.head(10))


# ============================================================
# 27. CAUSE-WISE SUMMARY
# ============================================================

if "Accident_Cause" in df.columns:

    cause_summary = (
        df.groupby("Accident_Cause")
        .agg(
            Accidents=("Accident_Cause", "size"),
            Casualties=("Casualties", "sum"),
            Fatalities=("Fatalities", "sum")
        )
        .sort_values(
            "Accidents",
            ascending=False
        )
    )

    print("\n========== CAUSE SUMMARY ==========")
    print(cause_summary)


# ============================================================
# 28. FIND MOST DANGEROUS LOCATION
# ============================================================

if "Location" in df.columns:

    dangerous_location = (
        df["Location"]
        .value_counts()
        .idxmax()
    )

    print("\nMost Accident-Prone Location:")
    print(dangerous_location)


# ============================================================
# 29. FIND MOST COMMON CAUSE
# ============================================================

if "Accident_Cause" in df.columns:

    common_cause = (
        df["Accident_Cause"]
        .value_counts()
        .idxmax()
    )

    print("\nMost Common Accident Cause:")
    print(common_cause)


# ============================================================
# 30. FIND MOST COMMON WEATHER
# ============================================================

if "Weather" in df.columns:

    common_weather = (
        df["Weather"]
        .value_counts()
        .idxmax()
    )

    print("\nMost Common Weather Condition:")
    print(common_weather)


# ============================================================
# 31. FIND MOST COMMON VEHICLE
# ============================================================

if "Vehicle_Type" in df.columns:

    common_vehicle = (
        df["Vehicle_Type"]
        .value_counts()
        .idxmax()
    )

    print("\nMost Common Vehicle Type:")
    print(common_vehicle)


# ============================================================
# 32. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("        FINAL TRAFFIC ACCIDENT ANALYSIS")
print("=" * 60)

print("Total Accidents:", total_accidents)

if "Casualties" in df.columns:
    print("Total Casualties:", df["Casualties"].sum())

if "Fatalities" in df.columns:
    print("Total Fatalities:", df["Fatalities"].sum())

if "Location" in df.columns:
    print(
        "Most Accident-Prone Location:",
        df["Location"].value_counts().idxmax()
    )

if "Accident_Cause" in df.columns:
    print(
        "Most Common Accident Cause:",
        df["Accident_Cause"].value_counts().idxmax()
    )

if "Weather" in df.columns:
    print(
        "Most Common Weather:",
        df["Weather"].value_counts().idxmax()
    )

if "Vehicle_Type" in df.columns:
    print(
        "Most Common Vehicle:",
        df["Vehicle_Type"].value_counts().idxmax()
    )

if "Severity" in df.columns:
    print(
        "Most Common Severity:",
        df["Severity"].value_counts().idxmax()
    )


# ============================================================
# 33. SAVE CLEANED DATASET
# ============================================================

df.to_csv(
    "cleaned_traffic_accidents.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("File: cleaned_traffic_accidents.csv")

print("\n========== PROJECT COMPLETED ==========")
