import pandas as pd
import numpy as np
import pickle
import os

class Preprocessor:
    def __init__(self):
        self.medians = {}
        self.train_sorted_values = {}
        self.train_pqs_by_role = {}
        self.train_pqs_by_tier = {}
        self.target_roles = []
        self.is_fitted = False
        
        # Word weights for kw_sentiment
        self.sentiment_weights = {
            'mükemmel': 3.0,
            'olağanüstü': 3.0,
            'üstün': 2.0,
            'başarılı': 2.0,
            'güçlü': 1.0,
            'uzmanlığı': 1.0,
            'iyi': 1.0,
            'deneyim': 1.0,
            'potansiyeli': 1.0,
            'eksik': -2.0,
            'zayıf': -2.0,
            'yetersiz': -2.0,
            'ancak': -1.0,
            'gelişim': -0.5,
            'çalışması': -0.5,
            'faydalı': -0.5
        }
        
        # OLS Coefficients for master_v4
        self.ols_coefs = {
            'project_quality_score': 22.8653,
            'technical_interview_score': 13.6514,
            'communication_score': 7.7306,
            'real_client_project_count': 5.9147,
            'portfolio_score': 5.8686,
            'problem_solving_score': 4.0513,
            'teamwork_score': 3.7382,
            'cloud_score': 3.6737,
            'github_repo_count': 3.6173,
            'devops_score': 2.7223,
            'backend_score': 2.7542,
            'hr_interview_score': 2.6950,
            'coding_score': 2.5995,
            'presentation_score': 2.3482,
            'github_avg_stars': 2.3028,
            'open_source_contribution_count': 2.1924,
            'leadership_score': 1.6785,
            'sql_score': 1.3194,
            'machine_learning_score': 0.6902,
            'data_structures_score': 0.0089,
            'frontend_score': -0.0203
        }
        
    def fit(self, df):
        # 1. Store medians for MAR columns
        mar_cols = ['english_exam_score', 'hr_interview_score', 'linkedin_profile_score', 'portfolio_score', 'internship_duration_months', 'github_avg_stars', 'open_source_contribution_count']
        for col in mar_cols:
            self.medians[col] = df[col].median()
            
        # 2. Store sorted values for out-of-sample ranking
        rank_cols = list(self.ols_coefs.keys())
        for col in rank_cols:
            vals = df[col].dropna().values
            self.train_sorted_values[col] = np.sort(vals)
            
        # 3. Store sorted values for role-wise and tier-wise ranking of project_quality_score
        temp_df = df.copy()
        temp_df['target_role'] = temp_df['target_role'].fillna('Unknown')
        temp_df['university_tier'] = temp_df['university_tier'].fillna('Unknown')
        
        for role in temp_df['target_role'].unique():
            vals = temp_df[temp_df['target_role'] == role]['project_quality_score'].dropna().values
            self.train_pqs_by_role[role] = np.sort(vals)
            
        for tier in temp_df['university_tier'].unique():
            vals = temp_df[temp_df['university_tier'] == tier]['project_quality_score'].dropna().values
            self.train_pqs_by_tier[tier] = np.sort(vals)
            
        # 4. Store target_role unique categories for dummy matching
        self.target_roles = sorted(df['target_role'].dropna().unique())
        
        self.is_fitted = True
        return self
        
    def transform(self, df):
        if not self.is_fitted:
            raise ValueError("Preprocessor has not been fitted yet!")
            
        data = df.copy()
        
        # 1. Missing indicators
        data['has_portfolio'] = data['portfolio_score'].notnull().astype(int)
        data['has_linkedin'] = data['linkedin_profile_score'].notnull().astype(int)
        
        # 2. Imputations
        data['internship_duration_months'] = np.where(
            data['internship_count'] == 0,
            0.0,
            data['internship_duration_months'].fillna(self.medians['internship_duration_months'])
        )
        
        data['github_avg_stars'] = np.where(
            data['github_repo_count'] == 0,
            0.0,
            data['github_avg_stars'].fillna(self.medians['github_avg_stars'])
        )
        data['open_source_contribution_count'] = np.where(
            data['github_repo_count'] == 0,
            0.0,
            data['open_source_contribution_count'].fillna(self.medians['open_source_contribution_count'])
        )
        
        for col in ['english_exam_score', 'hr_interview_score', 'linkedin_profile_score', 'portfolio_score']:
            data[col] = data[col].fillna(self.medians[col])
            
        # 3. Encode university_tier (ordinal)
        tier_map = {'Tier 1': 4, 'Tier 2': 3, 'Tier 3': 2, 'Tier 4': 1}
        data['university_tier_encoded'] = data['university_tier'].map(tier_map).fillna(2)
        
        # 4. Feature Engineering
        # kw_sentiment
        text_col = data['mentor_feedback_text'].fillna("").str.lower()
        kw_sentiment = pd.Series(0.0, index=data.index)
        for word, w in self.sentiment_weights.items():
            kw_sentiment += text_col.str.count(word) * w
        data['kw_sentiment'] = kw_sentiment
        data['feedback_length'] = text_col.str.len()
        
        # master_v4 (OOS Rank Composite)
        master_v4 = pd.Series(0.0, index=data.index)
        weight_sum = sum(self.ols_coefs.values())
        for col, w in self.ols_coefs.items():
            sorted_vals = self.train_sorted_values[col]
            ranks = np.searchsorted(sorted_vals, data[col].values) / len(sorted_vals)
            master_v4 += ranks * w
        data['master_v4'] = master_v4 / weight_sum
        
        # role_tech_alignment_score
        role_weights = {
            'AI Engineer': {'machine_learning_score': 0.4, 'problem_solving_score': 0.35, 'coding_score': 0.25},
            'MLOps Engineer': {'machine_learning_score': 0.3, 'devops_score': 0.4, 'cloud_score': 0.3},
            'DevOps Engineer': {'devops_score': 0.5, 'cloud_score': 0.3, 'coding_score': 0.2},
            'Backend Developer': {'backend_score': 0.4, 'sql_score': 0.3, 'coding_score': 0.3},
            'Frontend Developer': {'frontend_score': 0.5, 'coding_score': 0.3, 'portfolio_score': 0.2},
            'Data Scientist': {'machine_learning_score': 0.4, 'sql_score': 0.3, 'problem_solving_score': 0.3},
            'Data Analyst': {'sql_score': 0.4, 'problem_solving_score': 0.3, 'presentation_score': 0.3},
            'Software Developer': {'coding_score': 0.4, 'data_structures_score': 0.3, 'problem_solving_score': 0.3},
            'Cybersecurity Analyst': {'coding_score': 0.3, 'problem_solving_score': 0.3, 'presentation_score': 0.4},
            'Product Analyst': {'presentation_score': 0.4, 'communication_score': 0.3, 'problem_solving_score': 0.3}
        }
        
        tech_cols = ['coding_score', 'problem_solving_score', 'data_structures_score', 'sql_score', 
                     'machine_learning_score', 'backend_score', 'frontend_score', 'cloud_score', 'devops_score']
        avg_tech = data[tech_cols].mean(axis=1)
        
        def calculate_align(row):
            role = row['target_role']
            weights = role_weights.get(role, {})
            val = 0.0
            w_sum = 0.0
            for k, w in weights.items():
                if k in row:
                    val += row[k] * w
                    w_sum += w
            if w_sum > 0:
                return val / w_sum
            return row['avg_technical_score'] if 'avg_technical_score' in row else 60.0
            
        data['avg_technical_score'] = avg_tech
        data['technical_score_std'] = data[tech_cols].std(axis=1)
        data['role_tech_alignment_score'] = data.apply(calculate_align, axis=1)
        
        # experience_composite
        data['experience_composite'] = (
            data['real_client_project_count'] * 2.0 + 
            np.log1p(data['freelance_project_count']) * 1.5 + 
            data['internship_count'] * 1.0 + 
            data['hackathon_awards'] * 0.5
        )
        
        # log1p transforms
        data['log_freelance_project_count'] = np.log1p(data['freelance_project_count'])
        data['log_github_avg_stars'] = np.log1p(data['github_avg_stars'])
        data['log_open_source_contribution_count'] = np.log1p(data['open_source_contribution_count'])
        data['log_github_repo_count'] = np.log1p(data['github_repo_count'])
        data['log_applications_sent'] = np.log1p(data['applications_sent'])
        
        # interview_conversion_rate
        data['interview_conversion_rate'] = data['interviews_attended'] / (data['applications_sent'] + 1)
        
        # has_many_certifications
        data['has_many_certifications'] = (data['certification_count'] >= 7).astype(int)
        
        # avg_technical_score / cgpa ratio
        data['tech_to_gpa_ratio'] = data['avg_technical_score'] / (data['cgpa'] + 0.1)
        
        # year_trend
        data['year_trend'] = (data['application_year'] - 2019) / 7.0
        
        # 5. NEW EXTRA FEATURES & INTERACTIONS
        soft_cols = ['communication_score', 'teamwork_score', 'leadership_score', 'presentation_score']
        interview_cols = ['technical_interview_score', 'hr_interview_score']
        
        # balance_score
        data['balance_score'] = (
            data[soft_cols].mean(axis=1) + 
            data[tech_cols].mean(axis=1) + 
            data['project_quality_score'] + 
            data[interview_cols].mean(axis=1)
        ) / 4.0
        
        # combined_rank
        pqs_rank = np.searchsorted(self.train_sorted_values['project_quality_score'], data['project_quality_score'].values) / len(self.train_sorted_values['project_quality_score'])
        tech_rank = np.searchsorted(self.train_sorted_values['problem_solving_score'], avg_tech.values) / len(self.train_sorted_values['problem_solving_score']) # proxy
        tech_int_rank = np.searchsorted(self.train_sorted_values['technical_interview_score'], data['technical_interview_score'].values) / len(self.train_sorted_values['technical_interview_score'])
        data['combined_rank'] = (pqs_rank + tech_rank + tech_int_rank) / 3.0
        
        # pqs_rank_within_role
        def get_role_pqs_rank(row):
            role = row['target_role']
            val = row['project_quality_score']
            if pd.isna(val) or role not in self.train_pqs_by_role:
                return 0.5
            sorted_vals = self.train_pqs_by_role[role]
            return np.searchsorted(sorted_vals, val) / len(sorted_vals)
            
        data['pqs_rank_within_role'] = data.apply(get_role_pqs_rank, axis=1)
        
        # pqs_rank_within_tier
        def get_tier_pqs_rank(row):
            tier = row['university_tier']
            val = row['project_quality_score']
            if pd.isna(val) or tier not in self.train_pqs_by_tier:
                return 0.5
            sorted_vals = self.train_pqs_by_tier[tier]
            return np.searchsorted(sorted_vals, val) / len(sorted_vals)
            
        data['pqs_rank_within_tier'] = data.apply(get_tier_pqs_rank, axis=1)
        
        # soft_x_tech
        data['soft_x_tech'] = data[soft_cols].mean(axis=1) * avg_tech
        
        # top3_tech_mean
        data['top3_tech_mean'] = data[tech_cols].apply(lambda r: np.mean(sorted(r)[-3:]), axis=1)
        
        # Interactions
        data['cgpa_x_tier'] = data['cgpa'] * data['university_tier_encoded']
        data['project_quality_score_x_tier'] = data['project_quality_score'] * data['university_tier_encoded']
        data['technical_interview_score_x_tier'] = data['technical_interview_score'] * data['university_tier_encoded']
        data['avg_technical_score_x_tier'] = data['avg_technical_score'] * data['university_tier_encoded']
        data['cv_quality_score_x_portfolio'] = data['cv_quality_score'] * data['portfolio_score']
        data['technical_interview_score_x_coding'] = data['technical_interview_score'] * data['coding_score']
        
        # Extra Interactions
        data['hr_x_tech_interview'] = data['technical_interview_score'] * data['hr_interview_score']
        data['coding_x_problem_solving'] = data['coding_score'] * data['problem_solving_score']
        data['comm_x_teamwork'] = data['communication_score'] * data['teamwork_score']
        data['cgpa_x_tech_int'] = data['cgpa'] * data['technical_interview_score']
        data['cert_plus_bootcamp'] = data['certification_count'] + data['bootcamp_count']
        data['avg_internship_duration'] = data['internship_duration_months'] / (data['internship_count'] + 1)
        
        # 6. One-Hot Encode target_role manually to ensure identical test columns
        for role in self.target_roles:
            col_name = f"target_role_{role.replace(' ', '_')}"
            data[col_name] = (data['target_role'] == role).astype(int)
            
        # 7. Drop original text, IDs and dropped columns
        cols_to_drop = [
            'hobby', 'preferred_social_media_platform', 'age', 'attendance_rate', 
            'hackathon_count', 'department', 'graduation_year', 'university_tier', 
            'student_id', 'target_role', 'mentor_feedback_text', 'application_year'
        ]
        data = data.drop(columns=[c for c in cols_to_drop if c in data.columns])
        
        return data

    def save(self, file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)
            
    @staticmethod
    def load(file_path):
        with open(file_path, 'rb') as f:
            return pickle.load(f)
