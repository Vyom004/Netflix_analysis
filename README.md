# Netflix_analysis
# Netflix Movies & TV Shows Data Analysis
# Complete Data Analyst Portfolio Project
# Unicode-safe version for all systems
# Tools: Python, Pandas, Matplotlib, Seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set encoding for print statements
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.detach(), encoding='utf-8', errors='replace')

# Set style for better visualizations
plt.style.use('default')
sns.set_palette("husl")

print("NETFLIX DATA ANALYSIS PROJECT")
print("=" * 50)
print("Skills Demonstrated:")
print("- Data Cleaning & Preprocessing")
print("- Exploratory Data Analysis") 
print("- Statistical Analysis")
print("- Data Visualization")
print("- Business Insights")
print("=" * 50)

def load_and_explore_data():
    """Load Netflix dataset and perform initial exploration"""
    print("\nSTEP 1: DATA LOADING & EXPLORATION")
    print("-" * 40)
    
    # Create sample Netflix-like data (replace with real data loading)
    np.random.seed(42)
    
    # Sample data generation
    countries = ['United States', 'India', 'United Kingdom', 'Canada', 'France', 
                'South Korea', 'Japan', 'Spain', 'Germany', 'Brazil', 'Australia',
                'Mexico', 'Turkey', 'Argentina', 'Italy']
    
    genres = ['Drama', 'Comedy', 'Action', 'Horror', 'Romance', 'Thriller', 
             'Documentary', 'Crime', 'Animation', 'Family', 'Sci-Fi', 'Fantasy']
    
    ratings = ['TV-MA', 'TV-14', 'R', 'PG-13', 'TV-PG', 'PG', 'TV-Y', 'NR']
    
    n_records = 1000
    
    # Generate sample data
    data = {
        'show_id': ['s' + str(i+1) for i in range(n_records)],
        'type': np.random.choice(['Movie', 'TV Show'], n_records, p=[0.7, 0.3]),
        'title': ['Title ' + str(i+1) for i in range(n_records)],
        'country': np.random.choice(countries, n_records),
        'date_added': pd.date_range('2015-01-01', '2023-12-31', periods=n_records),
        'release_year': np.random.choice(range(1990, 2024), n_records),
        'rating': np.random.choice(ratings, n_records),
        'listed_in': np.random.choice(genres, n_records),
        'description': ['Description for title ' + str(i+1) for i in range(n_records)]
    }
    
    # Create duration column based on type
    durations = []
    types = np.random.choice(['Movie', 'TV Show'], n_records, p=[0.7, 0.3])
    for t in types:
        if t == 'Movie':
            durations.append(str(np.random.randint(80, 180)) + ' min')
        else:
            seasons = np.random.randint(1, 6)
            if seasons == 1:
                durations.append('1 Season')
            else:
                durations.append(str(seasons) + ' Seasons')
    
    data['duration'] = durations
    
    df = pd.DataFrame(data)
    
    # Add some missing values for realistic data cleaning
    missing_indices = np.random.choice(df.index, size=50, replace=False)
    df.loc[missing_indices[:20], 'country'] = np.nan
    df.loc[missing_indices[20:35], 'rating'] = np.nan
    df.loc[missing_indices[35:], 'date_added'] = np.nan
    
    print("Dataset loaded successfully!")
    print("Shape: " + str(df.shape))
    print("Columns: " + str(list(df.columns)))
    
    return df

def clean_data(df):
    """Clean and preprocess the dataset"""
    print("\nSTEP 2: DATA CLEANING & PREPROCESSING")
    print("-" * 40)
    
    df_clean = df.copy()
    
    # Check missing values
    missing_values = df_clean.isnull().sum()
    print("Missing Values:")
    for col, count in missing_values.items():
        if count > 0:
            print("- " + col + ": " + str(count))
    
    # Handle missing values
    print("\nHandling Missing Values...")
    df_clean['country'].fillna('Unknown', inplace=True)
    most_common_rating = df_clean['rating'].mode()[0]
    df_clean['rating'].fillna(most_common_rating, inplace=True)
    df_clean.dropna(subset=['date_added'], inplace=True)
    
    # Feature Engineering
    print("Feature Engineering...")
    df_clean['year_added'] = df_clean['date_added'].dt.year
    df_clean['month_added'] = df_clean['date_added'].dt.month
    df_clean['month_name'] = df_clean['date_added'].dt.month_name()
    df_clean['content_age'] = 2024 - df_clean['release_year']
    
    # Extract duration numbers
    df_clean['duration_minutes'] = df_clean.apply(
        lambda x: int(x['duration'].split()[0]) if x['type'] == 'Movie' and 'min' in x['duration'] 
        else np.nan, axis=1
    )
    
    df_clean['seasons_count'] = df_clean.apply(
        lambda x: int(x['duration'].split()[0]) if x['type'] == 'TV Show' and 'Season' in x['duration']
        else np.nan, axis=1
    )
    
    print("Data cleaning completed!")
    print("Final shape: " + str(df_clean.shape))
    
    return df_clean

def perform_eda(df):
    """Perform exploratory data analysis"""
    print("\nSTEP 3: EXPLORATORY DATA ANALYSIS")
    print("-" * 40)
    
    # Basic statistics
    total_titles = len(df)
    movies_count = len(df[df['type'] == 'Movie'])
    tv_shows_count = len(df[df['type'] == 'TV Show'])
    movies_pct = (movies_count / total_titles) * 100
    tv_shows_pct = (tv_shows_count / total_titles) * 100
    
    print("DATASET OVERVIEW:")
    print("- Total Titles: " + str(total_titles))
    print("- Movies: " + str(movies_count) + " (" + str(round(movies_pct, 1)) + "%)")
    print("- TV Shows: " + str(tv_shows_count) + " (" + str(round(tv_shows_pct, 1)) + "%)")
    print("- Countries: " + str(df['country'].nunique()))
    print("- Genres: " + str(df['listed_in'].nunique()))
    print("- Year Range: " + str(df['release_year'].min()) + " - " + str(df['release_year'].max()))
    
    return df

def statistical_analysis(df):
    """Perform statistical analysis"""
    print("\nSTEP 4: STATISTICAL ANALYSIS")
    print("-" * 40)
    
    # Release year statistics
    print("RELEASE YEAR STATISTICS:")
    print("- Mean Release Year: " + str(round(df['release_year'].mean(), 1)))
    print("- Median Release Year: " + str(df['release_year'].median()))
    print("- Most Common Release Year: " + str(df['release_year'].mode()[0]))
    print("- Standard Deviation: " + str(round(df['release_year'].std(), 1)))
    
    # Content age analysis
    print("\nCONTENT AGE STATISTICS:")
    print("- Average Content Age: " + str(round(df['content_age'].mean(), 1)) + " years")
    print("- Newest Content: " + str(df['content_age'].min()) + " years old")
    print("- Oldest Content: " + str(df['content_age'].max()) + " years old")
    
    # Top countries
    print("\nTOP 10 COUNTRIES BY CONTENT:")
    top_countries = df['country'].value_counts().head(10)
    for i, (country, count) in enumerate(top_countries.items(), 1):
        percentage = (count / len(df)) * 100
        print(str(i) + ". " + country + ": " + str(count) + " titles (" + str(round(percentage, 1)) + "%)")
    
    # Top genres
    print("\nTOP 10 GENRES:")
    top_genres = df['listed_in'].value_counts().head(10)
    for i, (genre, count) in enumerate(top_genres.items(), 1):
        percentage = (count / len(df)) * 100
        print(str(i) + ". " + genre + ": " + str(count) + " titles (" + str(round(percentage, 1)) + "%)")
    
    return df

def create_visualizations(df):
    """Create data visualizations"""
    print("\nSTEP 5: DATA VISUALIZATIONS")
    print("-" * 40)
    
    # Set up plotting
    plt.rcParams['figure.figsize'] = (12, 8)
    
    # 1. Content Type Distribution
    print("Creating Visualization 1: Content Type Distribution...")
    plt.figure(figsize=(10, 6))
    content_counts = df['type'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4']
    plt.pie(content_counts.values, labels=content_counts.index, autopct='%1.1f%%', 
            colors=colors, startangle=90)
    plt.title('Netflix Content Distribution: Movies vs TV Shows', fontsize=16, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    plt.show()
    
    # 2. Top Countries
    print("Creating Visualization 2: Top Countries...")
    plt.figure(figsize=(12, 8))
    top_countries = df['country'].value_counts().head(15)
    bars = plt.bar(range(len(top_countries)), top_countries.values, color='skyblue')
    plt.title('Top 15 Countries by Netflix Content', fontsize=16, fontweight='bold')
    plt.xlabel('Countries')
    plt.ylabel('Number of Titles')
    plt.xticks(range(len(top_countries)), top_countries.index, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                str(int(height)), ha='center', va='bottom')
    plt.tight_layout()
    plt.show()
    
    # 3. Content Addition Trends
    print("Creating Visualization 3: Addition Trends...")
    yearly_data = df.groupby('year_added').size().reset_index()
    yearly_data.columns = ['Year', 'Titles Added']
    
    plt.figure(figsize=(12, 6))
    plt.plot(yearly_data['Year'], yearly_data['Titles Added'], 
             marker='o', linewidth=3, markersize=8, color='#FF6B6B')
    plt.title('Netflix Content Addition Trends Over Time', fontsize=16, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('Number of Titles Added')
    plt.grid(True, alpha=0.3)
    plt.xticks(yearly_data['Year'], rotation=45)
    plt.tight_layout()
    plt.show()
    
    # 4. Release Year Distribution
    print("Creating Visualization 4: Release Year Distribution...")
    plt.figure(figsize=(12, 6))
    plt.hist(df['release_year'], bins=20, color='lightcoral', edgecolor='black', alpha=0.7)
    plt.title('Distribution of Content by Release Year', fontsize=16, fontweight='bold')
    plt.xlabel('Release Year')
    plt.ylabel('Number of Titles')
    plt.grid(axis='y', alpha=0.3)
    plt.axvline(df['release_year'].mean(), color='red', linestyle='--', 
                label='Mean: ' + str(round(df['release_year'].mean(), 1)))
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # 5. Top Genres
    print("Creating Visualization 5: Top Genres...")
    plt.figure(figsize=(12, 8))
    top_genres = df['listed_in'].value_counts().head(12)
    bars = plt.barh(range(len(top_genres)), top_genres.values, color='lightgreen')
    plt.title('Top 12 Genres on Netflix', fontsize=16, fontweight='bold')
    plt.xlabel('Number of Titles')
    plt.ylabel('Genres')
    plt.yticks(range(len(top_genres)), top_genres.index)
    plt.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 1, bar.get_y() + bar.get_height()/2,
                str(int(width)), ha='left', va='center')
    plt.tight_layout()
    plt.show()
    
    print("All visualizations created successfully!")
    return df

def generate_business_insights(df):
    """Generate business insights"""
    print("\nSTEP 6: BUSINESS INSIGHTS & RECOMMENDATIONS")
    print("=" * 50)
    
    # Calculate key metrics
    movies_pct = (len(df[df['type'] == 'Movie']) / len(df)) * 100
    top_country = df['country'].value_counts().index[0]
    top_country_pct = (df['country'].value_counts().iloc[0] / len(df)) * 100
    recent_years = df[df['release_year'] >= 2015]
    recent_pct = (len(recent_years) / len(df)) * 100
    top_genre = df['listed_in'].value_counts().index[0]
    top_genre_pct = (df['listed_in'].value_counts().iloc[0] / len(df)) * 100
    
    print("CONTENT STRATEGY INSIGHTS:")
    print("- Netflix focuses " + str(round(movies_pct, 1)) + "% on movies vs TV shows")
    print("- " + top_country + " dominates with " + str(round(top_country_pct, 1)) + "% of content")
    print("- " + str(round(recent_pct, 1)) + "% of content is from 2015 onwards")
    print("- " + top_genre + " leads genres at " + str(round(top_genre_pct, 1)) + "% of content")
    
    print("\nKEY RECOMMENDATIONS:")
    print("1. DIVERSIFICATION STRATEGY:")
    print("   - Expand content from underrepresented countries")
    print("   - Balance movie-to-TV show ratio based on engagement")
    
    print("2. CONTENT ACQUISITION:")
    print("   - Focus on trending genres for target demographics")
    print("   - Prioritize recent releases while maintaining classics")
    
    print("3. GLOBAL EXPANSION:")
    print("   - Invest in local content for emerging markets")
    print("   - Create region-specific content strategies")
    
    print("\nQUANTIFIED IMPACT:")
    print("- Growth Opportunity: " + str(round(100 - movies_pct, 1)) + "% potential in TV shows")
    print("- Geographic Reach: " + str(df['country'].nunique()) + " countries engaged")
    print("- Genre Diversity: " + str(df['listed_in'].nunique()) + " genres represented")
    
    return df

def run_complete_analysis():
    """Run the complete analysis"""
    print("STARTING NETFLIX DATA ANALYSIS PROJECT")
    print("This project demonstrates professional data analyst skills")
    print("=" * 50)
    
    try:
        # Execute all analysis steps
        df = load_and_explore_data()
        df_clean = clean_data(df)
        df_analyzed = perform_eda(df_clean)
        df_stats = statistical_analysis(df_analyzed)
        df_visualized = create_visualizations(df_stats)
        df_final = generate_business_insights(df_visualized)
        
        print("\n" + "=" * 50)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print("PROJECT SUMMARY:")
        print("- Dataset processed: " + str(len(df_final)) + " records")
        print("- Visualizations created: 5 comprehensive charts")
        print("- Business insights: 3 strategic recommendations")
        print("- Skills demonstrated: Complete data analysis workflow")
        
        print("\nDELIVERABLES READY:")
        print("- Python analysis code")
        print("- Statistical insights")
        print("- Data visualizations")
        print("- Business recommendations")
        print("- Portfolio-ready documentation")
        
        return df_final
        
    except Exception as e:
        print("Error in analysis: " + str(e))
        return None

# Execute the analysis
if __name__ == "__main__":
    final_dataset = run_complete_analysis()
    
    print("\nNEXT STEPS FOR YOUR PORTFOLIO:")
    print("1. Save this code to Google Colab or Jupyter")
    print("2. Upload real Netflix dataset from Kaggle")
    print("3. Create GitHub repository with results")
    print("4. Build dashboard in Looker Studio")
    print("5. Prepare presentation for interviews")
    
    print("\nINTERVIEW PREPARATION:")
    print("- Practice explaining each step")
    print("- Prepare business recommendations")
    print("- Be ready to discuss technical choices")
    print("- Have backup explanations ready")
    
    print("\nThis project demonstrates:")
    print("- Python programming proficiency")
    print("- Data manipulation with pandas")
    print("- Statistical analysis skills")
    print("- Business insight generation")
    print("- Professional visualization creation")
