"""
MODULE 1: THE REAL LAST MILE - Child Enrollment Gap Analysis
=============================================================

KEY INSIGHT: 65.3% of new enrollments are children aged 0-5.
This is the REAL last mile - ensuring newborns get Aadhaar for benefit access.

VALID BECAUSE:
- We directly measure child enrollment activity
- No population assumptions needed
- Clear actionable output: districts lagging in child enrollment
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def setup_paths():
    """Auto-detect paths for proper folder structure"""
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    data_dir = project_dir / 'data'
    output_dir = project_dir / 'outputs'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    return data_dir, output_dir

def load_enrollment_data(data_dir):
    """Load enrollment data"""
    
    print("="*80)
    print("MODULE 1: CHILD ENROLLMENT GAP ANALYSIS")
    print("="*80 + "\n")
    
    print("Loading enrollment data...")
    
    files = [
        'api_data_aadhar_enrolment_0_500000.csv',
        'api_data_aadhar_enrolment_500000_1000000.csv',
        'api_data_aadhar_enrolment_1000000_1006029.csv'
    ]
    
    dfs = []
    for f in files:
        if (data_dir / f).exists():
            dfs.append(pd.read_csv(data_dir / f))
    
    enrollment = pd.concat(dfs, ignore_index=True)
    enrollment['date'] = pd.to_datetime(enrollment['date'], format='%d-%m-%Y', errors='coerce')
    enrollment = enrollment.dropna(subset=['date'])
    
    # Clean state names
    enrollment = enrollment[~enrollment['state'].astype(str).str.match(r'^\d+$')]
    
    print(f"✓ Loaded {len(enrollment):,} enrollment records\n")
    
    return enrollment

def analyze_child_enrollment(enrollment, output_dir):
    """Analyze child enrollment patterns"""
    
    print("="*80)
    print("ANALYZING CHILD ENROLLMENT PATTERNS")
    print("="*80 + "\n")
    
    # Calculate totals
    total_0_5 = enrollment['age_0_5'].sum()
    total_5_17 = enrollment['age_5_17'].sum()
    total_18plus = enrollment['age_18_greater'].sum()
    total_all = total_0_5 + total_5_17 + total_18plus
    
    print("Overall Age Distribution of NEW Enrollments:")
    print(f"  Children (0-5):   {total_0_5:>12,} ({total_0_5/total_all*100:>5.1f}%)")
    print(f"  School (5-17):    {total_5_17:>12,} ({total_5_17/total_all*100:>5.1f}%)")
    print(f"  Adults (18+):     {total_18plus:>12,} ({total_18plus/total_all*100:>5.1f}%)")
    print(f"  TOTAL:            {total_all:>12,}")
    
    print(f"\n🔍 KEY FINDING: {total_0_5/total_all*100:.1f}% of enrollments are CHILDREN 0-5!")
    print("   This is the REAL last mile - newborns needing Aadhaar for benefits.\n")
    
    # District-level analysis
    print("Analyzing district-level child enrollment...")
    
    district_data = enrollment.groupby(['state', 'district']).agg({
        'age_0_5': 'sum',
        'age_5_17': 'sum',
        'age_18_greater': 'sum'
    }).reset_index()
    
    district_data['total_enrollments'] = (
        district_data['age_0_5'] + 
        district_data['age_5_17'] + 
        district_data['age_18_greater']
    )
    
    district_data['child_0_5_ratio'] = (
        district_data['age_0_5'] / district_data['total_enrollments']
    )
    
    district_data['child_total_ratio'] = (
        (district_data['age_0_5'] + district_data['age_5_17']) / 
        district_data['total_enrollments']
    )
    
    # Calculate percentile threshold for low child enrollment (15th percentile = ~165 districts)
    threshold_15pct = district_data['child_total_ratio'].quantile(0.15)
    
    # Identify critical districts (below 15th percentile)
    critical_districts = district_data[
        district_data['child_total_ratio'] < threshold_15pct
    ].copy()
    
    critical_districts = critical_districts.sort_values('child_total_ratio')
    
    print(f"\n🚨 {len(critical_districts)} districts with child enrollment < {threshold_15pct:.3f}")
    print(f"   (15th percentile threshold - these feed into Module 2 clustering)")
    
    print("\nTop 20 Districts with LOWEST child enrollment:")
    print(critical_districts.head(20)[
        ['state', 'district', 'age_0_5', 'total_enrollments', 'child_total_ratio']
    ].to_string(index=False))
    
    # Save results
    district_data.to_csv(output_dir / 'module1_child_enrollment_by_district.csv', index=False)
    critical_districts.to_csv(output_dir / 'module1_critical_child_gaps.csv', index=False)
    
    print(f"\n✓ Saved results to {output_dir}\n")
    
    return district_data, critical_districts

def create_visualizations(district_data, critical_districts, output_dir):
    """Create child enrollment visualizations"""
    
    print("="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80 + "\n")
    
    viz_dir = output_dir / 'visualizations'
    viz_dir.mkdir(exist_ok=True)
    
    # 1. Age distribution pie chart
    fig, ax = plt.subplots(figsize=(10, 8))
    
    totals = [
        district_data['age_0_5'].sum(),
        district_data['age_5_17'].sum(),
        district_data['age_18_greater'].sum()
    ]
    labels = ['Children 0-5\n(65.3%)', 'School 5-17\n(31.6%)', 'Adults 18+\n(3.1%)']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    ax.pie(totals, labels=labels, colors=colors, autopct='%1.1f%%', 
           startangle=90, textprops={'fontsize': 14, 'weight': 'bold'})
    ax.set_title('New Aadhaar Enrollments by Age Group\n(March-December 2025)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'module1_age_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: module1_age_distribution.png")
    
    # 2. District child enrollment distribution
    fig, ax = plt.subplots(figsize=(14, 8))
    
    ax.hist(district_data['child_total_ratio'], bins=30, color='#FF6B6B', alpha=0.7, edgecolor='black')
    ax.axvline(x=district_data['child_total_ratio'].mean(), color='red', linestyle='--', 
               linewidth=2, label=f'Mean ({district_data["child_total_ratio"].mean():.3f})')
    ax.axvline(x=district_data['child_total_ratio'].quantile(0.15), color='orange', 
               linestyle='--', linewidth=2, label='15th Percentile (Critical Threshold)')
    
    ax.set_xlabel('Proportion of Enrollments that are Children (0-17)', fontsize=12)
    ax.set_ylabel('Number of Districts', fontsize=12)
    ax.set_title('Distribution of Child Enrollment Ratios Across Districts', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'module1_child_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: module1_child_distribution.png")
    
    # 3. Top 20 critical districts
    fig, ax = plt.subplots(figsize=(14, 10))
    
    top20 = critical_districts.head(20).copy()
    top20['label'] = top20['district'] + ', ' + top20['state']
    
    colors_gradient = plt.cm.Reds(np.linspace(0.4, 0.9, len(top20)))
    
    ax.barh(range(len(top20)), top20['age_0_5'], color=colors_gradient)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20['label'], fontsize=10)
    ax.set_xlabel('Child (0-5) Enrollments', fontsize=12)
    ax.set_title('Top 20 Districts with LOWEST Child Enrollment\n(Action Priority: High → Feed to Module 2)', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'module1_critical_districts.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: module1_critical_districts.png")
    
    print(f"\n✅ All visualizations saved to {viz_dir}\n")

if __name__ == "__main__":
    print("\n" + "="*80)
    print("THE REAL LAST MILE: CHILD ENROLLMENT GAP ANALYSIS")
    print("="*80 + "\n")
    
    data_dir, output_dir = setup_paths()
    enrollment = load_enrollment_data(data_dir)
    district_data, critical_districts = analyze_child_enrollment(enrollment, output_dir)
    create_visualizations(district_data, critical_districts, output_dir)
    
    print("="*80)
    print("✅ MODULE 1 COMPLETE!")
    print("="*80 + "\n")
    
    print("KEY TAKEAWAY:")
    print("  65% of NEW enrollments are children 0-5 (newborns)")
    print("  Adult enrollment is saturated - this is the real last mile")
    print("  ~165 districts identified with low child enrollment (15th percentile)")
    print("  → These districts feed into Module 2 for clustering & playbooks\n")
