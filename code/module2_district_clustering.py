"""
Module 2: District Clustering & Operational Playbooks
======================================================

PURPOSE: Take the ~165 districts identified in Module 1 with low child enrollment
         and cluster them into operational categories for targeted interventions.
         
KEY INSIGHT: Not all low-enrollment districts are the same. Urban concentrated
            districts need different strategies than rural dispersed ones.

APPROACH: K-means clustering on district characteristics → Assign playbooks
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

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

# Threshold from Module 1 (15th percentile)
CHILD_RATIO_THRESHOLD = 0.948

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

def load_enrollment_data(data_dir):
    """Load and combine all enrollment data files."""
    print("="*80)
    print("MODULE 2: DISTRICT CLUSTERING & OPERATIONAL PLAYBOOKS")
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
    print(f"✓ Loaded {len(enrollment):,} enrollment records\n")
    return enrollment

def calculate_district_metrics(enrollment):
    """Calculate key metrics for each district."""
    print("Calculating district-level metrics...")
    
    # Aggregate by district
    district_stats = enrollment.groupby(['state', 'district']).agg({
        'age_0_5': 'sum',
        'age_5_17': 'sum',
        'age_18_greater': 'sum',
        'pincode': 'nunique',
        'date': 'count'
    }).reset_index()
    
    district_stats.columns = ['state', 'district', 'children_0_5', 'children_5_17', 
                             'adults', 'unique_pincodes', 'transaction_count']
    
    # Calculate derived metrics
    district_stats['total_children'] = district_stats['children_0_5'] + district_stats['children_5_17']
    district_stats['total_enrollments'] = (district_stats['children_0_5'] + 
                                          district_stats['children_5_17'] + 
                                          district_stats['adults'])
    district_stats['child_ratio'] = (district_stats['total_children'] / 
                                    district_stats['total_enrollments'])
    district_stats['avg_enrollments_per_pincode'] = (district_stats['total_enrollments'] / 
                                                     district_stats['unique_pincodes'])
    district_stats['transactions_per_enrollment'] = (district_stats['transaction_count'] / 
                                                     district_stats['total_enrollments'])
    district_stats['geographic_spread'] = (district_stats['unique_pincodes'] / 
                                          (district_stats['total_enrollments'] / 1000))
    
    print(f"✓ Calculated metrics for {len(district_stats)} districts\n")
    return district_stats

def identify_target_districts(district_stats):
    """Identify districts with low child enrollment ratios (from Module 1)."""
    print(f"Identifying districts with child ratio < {CHILD_RATIO_THRESHOLD}...")
    
    target_districts = district_stats[
        district_stats['child_ratio'] < CHILD_RATIO_THRESHOLD
    ].copy()
    
    target_districts = target_districts.sort_values('child_ratio')
    
    print(f"✓ Identified {len(target_districts)} target districts")
    print(f"  Child ratio range: {target_districts['child_ratio'].min():.3f} - {target_districts['child_ratio'].max():.3f}\n")
    
    return target_districts

# ============================================================================
# FEATURE ENGINEERING FOR CLUSTERING
# ============================================================================

def engineer_clustering_features(target_districts):
    """Engineer features for clustering analysis."""
    print("Engineering clustering features...")
    
    features_df = target_districts.copy()
    
    # Feature 1: Enrollment Volume (log scale)
    features_df['log_total_enrollments'] = np.log1p(features_df['total_enrollments'])
    
    # Feature 2: Geographic Concentration
    features_df['concentration'] = 1 / (features_df['geographic_spread'] + 0.1)
    
    # Feature 3: Urbanization Proxy
    features_df['urbanization'] = features_df['avg_enrollments_per_pincode']
    
    # Feature 4: Child Enrollment Gap Severity
    features_df['gap_severity'] = CHILD_RATIO_THRESHOLD - features_df['child_ratio']
    
    # Feature 5: Infrastructure Density
    features_df['infrastructure_density'] = features_df['unique_pincodes']
    
    # Feature 6: Transaction Efficiency
    features_df['transaction_efficiency'] = features_df['transactions_per_enrollment']
    
    print("✓ Features engineered\n")
    return features_df

# ============================================================================
# CLUSTERING ANALYSIS
# ============================================================================

def perform_clustering(features_df, n_clusters=4):
    """Perform K-means clustering on district features."""
    print(f"Performing K-means clustering with {n_clusters} clusters...")
    
    # Select features for clustering
    clustering_features = [
        'log_total_enrollments',
        'concentration',
        'urbanization',
        'gap_severity',
        'infrastructure_density',
        'transaction_efficiency'
    ]
    
    X = features_df[clustering_features].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=50)
    features_df['cluster'] = kmeans.fit_predict(X_scaled)
    
    # Calculate silhouette score
    silhouette = silhouette_score(X_scaled, features_df['cluster'])
    print(f"✓ Silhouette Score: {silhouette:.3f}")
    
    # Print cluster distribution
    print("\nCluster Distribution:")
    for cluster_id in range(n_clusters):
        count = (features_df['cluster'] == cluster_id).sum()
        print(f"  Cluster {cluster_id}: {count} districts")
    print()
    
    return features_df, scaler, kmeans

# ============================================================================
# CLUSTER INTERPRETATION & PLAYBOOKS
# ============================================================================

def interpret_clusters(clustered_df):
    """Interpret clusters and assign meaningful labels with playbooks."""
    print("Interpreting clusters and assigning playbooks...\n")
    
    cluster_profiles = {}
    
    for cluster_id in sorted(clustered_df['cluster'].unique()):
        cluster_data = clustered_df[clustered_df['cluster'] == cluster_id]
        
        profile = {
            'cluster_id': cluster_id,
            'size': len(cluster_data),
            'avg_child_ratio': cluster_data['child_ratio'].mean(),
            'avg_total_enrollments': cluster_data['total_enrollments'].mean(),
            'avg_pincodes': cluster_data['unique_pincodes'].mean(),
            'avg_urbanization': cluster_data['urbanization'].mean(),
            'avg_concentration': cluster_data['concentration'].mean(),
            'avg_gap_severity': cluster_data['gap_severity'].mean(),
            'total_children_affected': cluster_data['total_children'].sum(),
            'total_adults': cluster_data['adults'].sum()
        }
        
        cluster_profiles[cluster_id] = profile
    
    # Convert to DataFrame
    profiles_df = pd.DataFrame(cluster_profiles).T
    
    # Assign labels and playbooks
    labels = assign_cluster_labels(profiles_df, clustered_df)
    playbooks = assign_playbooks(labels)
    
    return labels, playbooks, profiles_df

def assign_cluster_labels(profiles_df, clustered_df):
    """Assign meaningful labels to clusters."""
    labels = {}
    
    for idx, row in profiles_df.iterrows():
        cluster_id = int(idx)
        
        urbanization = row['avg_urbanization']
        concentration = row['avg_concentration']
        enrollments = row['avg_total_enrollments']
        
        if urbanization > profiles_df['avg_urbanization'].median() and concentration > profiles_df['avg_concentration'].median():
            label = "Urban Concentrated"
            description = "High-density urban districts with concentrated populations"
        elif urbanization <= profiles_df['avg_urbanization'].median() and concentration <= profiles_df['avg_concentration'].median():
            label = "Rural Dispersed"
            description = "Low-density rural districts with geographically spread populations"
        elif enrollments > profiles_df['avg_total_enrollments'].median():
            label = "High-Volume Mixed"
            description = "Large districts with mixed urban-rural characteristics"
        else:
            label = "Resource-Constrained"
            description = "Districts with limited infrastructure and enrollment challenges"
        
        labels[cluster_id] = {
            'label': label,
            'description': description,
            'characteristics': {
                'urbanization': 'High' if urbanization > profiles_df['avg_urbanization'].median() else 'Low',
                'concentration': 'High' if concentration > profiles_df['avg_concentration'].median() else 'Low',
                'volume': 'High' if enrollments > profiles_df['avg_total_enrollments'].median() else 'Low'
            }
        }
    
    return labels

def assign_playbooks(labels):
    """Assign operational playbooks to each cluster."""
    playbooks = {}
    
    for cluster_id, label_info in labels.items():
        label = label_info['label']
        
        if label == "Urban Concentrated":
            playbooks[cluster_id] = {
                'primary_strategy': 'Hospital & School Partnerships',
                'interventions': [
                    'Partner with maternity hospitals for newborn enrollment drives',
                    'Set up permanent enrollment kiosks in major hospitals',
                    'Collaborate with private schools for enrollment camps',
                    'Deploy mobile enrollment vans in residential complexes',
                    'Leverage digital awareness campaigns via social media'
                ],
                'success_metrics': [
                    'Enrollments per hospital partnership',
                    'Walk-in enrollment rate at kiosks',
                    'Digital campaign reach and conversion'
                ],
                'estimated_cost_per_enrollment': 250,
                'implementation_timeline': '3-6 months'
            }
        
        elif label == "Rural Dispersed":
            playbooks[cluster_id] = {
                'primary_strategy': 'Community Health Worker Network',
                'interventions': [
                    'Train ASHA workers and Anganwadi workers as enrollment facilitators',
                    'Deploy monthly mobile enrollment camps at Gram Panchayat level',
                    'Integrate enrollment with immunization drives',
                    'Provide tablet-based enrollment kits to field workers',
                    'Establish enrollment centers at Primary Health Centers'
                ],
                'success_metrics': [
                    'ASHA worker enrollment throughput',
                    'Camp attendance and conversion rates',
                    'Coverage of remote villages'
                ],
                'estimated_cost_per_enrollment': 450,
                'implementation_timeline': '6-12 months'
            }
        
        elif label == "High-Volume Mixed":
            playbooks[cluster_id] = {
                'primary_strategy': 'Hybrid Permanent + Mobile Infrastructure',
                'interventions': [
                    'Establish additional permanent enrollment centers in urban cores',
                    'Deploy weekly mobile camps in peri-urban and rural areas',
                    'Partner with district administration for awareness campaigns',
                    'Set up school-based enrollment programs',
                    'Leverage existing banking/post office networks'
                ],
                'success_metrics': [
                    'Center utilization rates',
                    'Geographic coverage of mobile camps',
                    'Partnership engagement levels'
                ],
                'estimated_cost_per_enrollment': 350,
                'implementation_timeline': '6-9 months'
            }
        
        else:  # Resource-Constrained
            playbooks[cluster_id] = {
                'primary_strategy': 'Resource Pooling & Capacity Building',
                'interventions': [
                    'Pool resources from multiple nearby districts',
                    'Train local youth as temporary enrollment facilitators',
                    'Establish shared mobile units serving multiple districts',
                    'Partner with NGOs working in the region',
                    'Implement simplified enrollment processes for remote areas'
                ],
                'success_metrics': [
                    'Resource utilization efficiency',
                    'Local facilitator productivity',
                    'Multi-district coverage expansion'
                ],
                'estimated_cost_per_enrollment': 400,
                'implementation_timeline': '9-12 months'
            }
    
    return playbooks

# ============================================================================
# OUTPUT GENERATION
# ============================================================================

def generate_cluster_summary(clustered_df, labels, playbooks, profiles_df):
    """Generate comprehensive cluster summary."""
    print("Generating cluster summary...")
    
    summary_rows = []
    
    for cluster_id in sorted(clustered_df['cluster'].unique()):
        cluster_data = clustered_df[clustered_df['cluster'] == cluster_id]
        label_info = labels[cluster_id]
        playbook = playbooks[cluster_id]
        
        summary = {
            'Cluster_ID': cluster_id,
            'Cluster_Label': label_info['label'],
            'Description': label_info['description'],
            'Districts_Count': len(cluster_data),
            'Total_Children_Affected': cluster_data['total_children'].sum(),
            'Total_Adults': cluster_data['adults'].sum(),
            'Avg_Child_Ratio': cluster_data['child_ratio'].mean(),
            'Avg_Enrollments': cluster_data['total_enrollments'].mean(),
            'Avg_Pincodes': cluster_data['unique_pincodes'].mean(),
            'Primary_Strategy': playbook['primary_strategy'],
            'Cost_Per_Enrollment_Rs': playbook['estimated_cost_per_enrollment'],
            'Implementation_Timeline': playbook['implementation_timeline'],
            'Top_States': ', '.join(cluster_data['state'].value_counts().head(3).index.tolist())
        }
        
        summary_rows.append(summary)
    
    summary_df = pd.DataFrame(summary_rows)
    return summary_df

def generate_district_assignments(clustered_df, labels):
    """Generate district-level cluster assignments."""
    print("Generating district-level assignments...")
    
    assignments = clustered_df[['state', 'district', 'cluster', 'child_ratio', 
                                'total_enrollments', 'total_children', 'unique_pincodes',
                                'urbanization', 'concentration', 'gap_severity']].copy()
    
    assignments['cluster_label'] = assignments['cluster'].map(
        lambda x: labels[x]['label']
    )
    assignments['cluster_description'] = assignments['cluster'].map(
        lambda x: labels[x]['description']
    )
    
    assignments = assignments.sort_values(['cluster', 'child_ratio'])
    
    return assignments

def generate_intervention_details(playbooks):
    """Generate detailed intervention plans."""
    print("Generating intervention details...")
    
    intervention_rows = []
    
    for cluster_id, playbook in playbooks.items():
        for idx, intervention in enumerate(playbook['interventions'], 1):
            intervention_rows.append({
                'Cluster_ID': cluster_id,
                'Intervention_Priority': idx,
                'Intervention': intervention,
                'Primary_Strategy': playbook['primary_strategy']
            })
    
    interventions_df = pd.DataFrame(intervention_rows)
    return interventions_df

def calculate_roi(clustered_df, playbooks):
    """Calculate ROI for cluster-based interventions."""
    print("Calculating ROI...")
    
    roi_data = []
    
    for cluster_id in sorted(clustered_df['cluster'].unique()):
        cluster_data = clustered_df[clustered_df['cluster'] == cluster_id]
        playbook = playbooks[cluster_id]
        
        children_affected = cluster_data['total_children'].sum()
        cost_per_enrollment = playbook['estimated_cost_per_enrollment']
        
        # Assume 60% reach
        reachable_children = children_affected * 0.60
        total_cost = reachable_children * cost_per_enrollment
        
        # Benefits: ₹140,000 per child over 5 years
        benefit_per_child = 140000
        total_benefit = reachable_children * benefit_per_child
        net_benefit = total_benefit - total_cost
        roi = (net_benefit / total_cost) * 100 if total_cost > 0 else 0
        
        roi_data.append({
            'Cluster_ID': cluster_id,
            'Children_Affected': children_affected,
            'Reachable_Children_60pct': int(reachable_children),
            'Cost_Per_Enrollment_Rs': cost_per_enrollment,
            'Total_Cost_Cr': total_cost / 10000000,
            'Total_Benefit_Cr': total_benefit / 10000000,
            'Net_Benefit_Cr': net_benefit / 10000000,
            'ROI_Percent': roi,
            'Payback_Period_Years': (total_cost / (total_benefit / 5)) if total_benefit > 0 else 0
        })
    
    roi_df = pd.DataFrame(roi_data)
    return roi_df

def save_outputs(summary_df, assignments_df, interventions_df, roi_df, output_dir):
    """Save all outputs to CSV files."""
    print("\nSaving outputs...")
    
    summary_df.to_csv(output_dir / 'module2_cluster_summary.csv', index=False)
    print(f"  ✓ Saved: module2_cluster_summary.csv")
    
    assignments_df.to_csv(output_dir / 'module2_district_assignments.csv', index=False)
    print(f"  ✓ Saved: module2_district_assignments.csv")
    
    interventions_df.to_csv(output_dir / 'module2_intervention_details.csv', index=False)
    print(f"  ✓ Saved: module2_intervention_details.csv")
    
    roi_df.to_csv(output_dir / 'module2_roi_analysis.csv', index=False)
    print(f"  ✓ Saved: module2_roi_analysis.csv")

def print_summary(summary_df, roi_df):
    """Print analysis summary."""
    print("\n" + "="*80)
    print("MODULE 2: DISTRICT CLUSTERING & PLAYBOOKS - SUMMARY")
    print("="*80)
    
    print("\nCLUSTER OVERVIEW:")
    print(summary_df[['Cluster_Label', 'Districts_Count', 'Total_Children_Affected', 
                     'Primary_Strategy']].to_string(index=False))
    
    print("\n\nROI ANALYSIS:")
    print(roi_df[['Cluster_ID', 'Reachable_Children_60pct', 'Total_Cost_Cr', 
                 'Net_Benefit_Cr', 'ROI_Percent']].to_string(index=False))
    
    total_children = summary_df['Total_Children_Affected'].sum()
    total_cost = roi_df['Total_Cost_Cr'].sum()
    total_benefit = roi_df['Net_Benefit_Cr'].sum()
    avg_roi = roi_df['ROI_Percent'].mean()
    
    print("\n\nOVERALL IMPACT:")
    print(f"  Total Children Affected: {total_children:,.0f}")
    print(f"  Total Implementation Cost: ₹{total_cost:.2f} Crores")
    print(f"  Total Net Benefit: ₹{total_benefit:.2f} Crores")
    print(f"  Average ROI: {avg_roi:.1f}%")
    
    print("\n" + "="*80)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    data_dir, output_dir = setup_paths()
    
    # Load data
    enrollment = load_enrollment_data(data_dir)
    
    # Calculate district metrics
    district_stats = calculate_district_metrics(enrollment)
    
    # Identify target districts (from Module 1 threshold)
    target_districts = identify_target_districts(district_stats)
    
    # Engineer features
    features_df = engineer_clustering_features(target_districts)
    
    # Perform clustering
    clustered_df, scaler, kmeans = perform_clustering(features_df, n_clusters=4)
    
    # Interpret clusters and assign playbooks
    labels, playbooks, profiles_df = interpret_clusters(clustered_df)
    
    # Generate outputs
    summary_df = generate_cluster_summary(clustered_df, labels, playbooks, profiles_df)
    assignments_df = generate_district_assignments(clustered_df, labels)
    interventions_df = generate_intervention_details(playbooks)
    roi_df = calculate_roi(clustered_df, playbooks)
    
    # Save outputs
    save_outputs(summary_df, assignments_df, interventions_df, roi_df, output_dir)
    
    # Print summary
    print_summary(summary_df, roi_df)
    
    print("\n✅ Module 2 analysis complete!")
    print(f"All outputs saved to: {output_dir}")
    print("="*80)

if __name__ == "__main__":
    main()
