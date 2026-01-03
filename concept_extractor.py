"""
Advanced Concept Extraction for Scientific Research
Extracts research concepts, entities, and relationships from papers
"""

import re
import json
from typing import List, Dict, Tuple
from collections import defaultdict, Counter
from langchain_core.documents import Document
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk
from nltk.stem import WordNetLemmatizer
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


class ConceptExtractor:
    """Advanced concept extraction for scientific papers"""
    
    def __init__(self):
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/stopwords')
            nltk.data.find('taggers/averaged_perceptron_tagger')
            nltk.data.find('chunkers/maxent_ne_chunker')
            nltk.data.find('corpora/words')
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk.download('averaged_perceptron_tagger', quiet=True)
            nltk.download('maxent_ne_chunker', quiet=True)
            nltk.download('words', quiet=True)
            nltk.download('wordnet', quiet=True)
        
        # Load spacy model if available
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            self.nlp = None
            print("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
        
        # Initialize lemmatizer
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Research-specific terms
        self.research_terms = {
            'algorithms': ['algorithm', 'method', 'approach', 'technique', 'procedure', 'framework'],
            'models': ['model', 'architecture', 'network', 'system', 'framework', 'platform'],
            'evaluation': ['performance', 'evaluation', 'benchmark', 'experiment', 'results', 'accuracy'],
            'data': ['dataset', 'data', 'corpus', 'collection', 'sample', 'training', 'testing'],
            'techniques': ['learning', 'training', 'optimization', 'inference', 'prediction', 'classification']
        }
        
        # Research domains and their associated concepts
        self.domain_concepts = {
            'machine_learning': [
                'neural network', 'deep learning', 'machine learning', 'classification', 'regression',
                'supervised learning', 'unsupervised learning', 'reinforcement learning', 'deep neural network',
                'convolutional neural network', 'recurrent neural network', 'transformer', 'attention',
                'gradient descent', 'backpropagation', 'overfitting', 'underfitting', 'cross-validation'
            ],
            'computer_vision': [
                'image processing', 'object detection', 'image recognition', 'computer vision', 'image segmentation',
                'feature extraction', 'image classification', 'visual recognition', 'image analysis', 'optical flow',
                'image filtering', 'edge detection', 'pattern recognition', 'visual features'
            ],
            'natural_language_processing': [
                'natural language processing', 'text analysis', 'language model', 'sentiment analysis',
                'text classification', 'named entity recognition', 'part-of-speech tagging', 'parsing',
                'machine translation', 'question answering', 'text generation', 'language understanding'
            ],
            'artificial_intelligence': [
                'artificial intelligence', 'expert system', 'knowledge representation', 'reasoning',
                'planning', 'search algorithms', 'heuristics', 'constraint satisfaction', 'logical reasoning',
                'intelligent agents', 'decision making', 'problem solving'
            ]
        }
    
    def extract_concepts_by_category(self, text: str) -> Dict[str, List[str]]:
        """Extract concepts organized by category"""
        
        concepts = {
            'technical_terms': self.extract_technical_terms(text),
            'algorithms': self.extract_algorithms(text),
            'datasets': self.extract_datasets(text),
            'evaluation_metrics': self.extract_evaluation_metrics(text),
            'research_methods': self.extract_research_methods(text),
            'domain_specific': self.extract_domain_specific_concepts(text)
        }
        
        return concepts
    
    def extract_technical_terms(self, text: str) -> List[str]:
        """Extract technical terms using pattern matching and NLP"""
        
        # Common technical patterns
        patterns = [
            r'\b(?:neural network|deep learning|machine learning|artificial intelligence)\b',
            r'\b(?:algorithm|method|approach|technique|framework|model)\b(?:\s+(?:for|of|in|to)\s+\w+)?',
            r'\b(?:CNN|RNN|Transformer|LSTM|GRU|GAN|VAE|BERT|GPT)\b',
            r'\b(?:gradient descent|backpropagation|optimization|regularization)\b'
        ]
        
        found_terms = []
        text_lower = text.lower()
        
        # Pattern matching
        for pattern in patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            found_terms.extend([match.title() for match in matches])
        
        # spaCy entity extraction if available
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ['ORG', 'PRODUCT', 'WORK_OF_ART', 'TECH']:  # Adjusted labels
                    found_terms.append(ent.text)
        
        return list(set(found_terms))[:10]  # Return top 10 unique terms
    
    def extract_algorithms(self, text: str) -> List[str]:
        """Extract algorithm names and method names"""
        
        algorithm_patterns = [
            r'\b(?:gradient descent|backpropagation|expectation maximization|simulated annealing)\b',
            r'\b(?:k-means|k-means clustering|hierarchical clustering|dbscan)\b',
            r'\b(?:decision tree|random forest|support vector machine|naive bayes)\b',
            r'\b(?:genetic algorithm|particle swarm|ant colony|bee colony)\b'
        ]
        
        found_algorithms = []
        for pattern in algorithm_patterns:
            matches = re.findall(pattern, text.lower())
            found_algorithms.extend([match.title() for match in matches])
        
        return list(set(found_algorithms))
    
    def extract_datasets(self, text: str) -> List[str]:
        """Extract dataset names"""
        
        # Common dataset patterns
        dataset_patterns = [
            r'\b(?:MNIST|CIFAR|ImageNet|COCO|WikiText|Cornell Movie|20 Newsgroups)\b',
            r'\b(?:UCI|KEEL|Kaggle)\s+\w+',
            r'\b(?:\d{4})\s+(?:dataset|corpus|collection)',
        ]
        
        found_datasets = []
        for pattern in dataset_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            found_datasets.extend(matches)
        
        return list(set(found_datasets))
    
    def extract_evaluation_metrics(self, text: str) -> List[str]:
        """Extract evaluation metrics"""
        
        metrics = [
            'accuracy', 'precision', 'recall', 'f1-score', 'f1 score',
            'auc', 'roc', 'mse', 'rmse', 'mae',
            'bleu', 'rouge', 'perplexity', 'bleu score',
            'map', 'mrr', 'ndcg'
        ]
        
        found_metrics = []
        text_lower = text.lower()
        
        for metric in metrics:
            if metric in text_lower:
                found_metrics.append(metric.title())
        
        return list(set(found_metrics))
    
    def extract_research_methods(self, text: str) -> List[str]:
        """Extract research methodology terms"""
        
        methods = [
            'cross-validation', 'grid search', 'random search', 'bayesian optimization',
            'ablation study', 'statistical test', 'hypothesis testing', 'confidence interval',
            'feature selection', 'feature engineering', 'data augmentation', 'regularization'
        ]
        
        found_methods = []
        text_lower = text.lower()
        
        for method in methods:
            if method in text_lower:
                found_methods.append(method.title())
        
        return list(set(found_methods))
    
    def extract_domain_specific_concepts(self, text: str) -> List[str]:
        """Extract domain-specific concepts based on keywords"""
        
        text_lower = text.lower()
        domain_matches = defaultdict(list)
        
        # Check each domain
        for domain, concepts in self.domain_concepts.items():
            for concept in concepts:
                if concept in text_lower:
                    domain_matches[domain].append(concept.title())
        
        # Flatten and return top concepts
        all_concepts = []
        for concepts in domain_matches.values():
            all_concepts.extend(concepts)
        
        return list(set(all_concepts))[:15]
    
    def extract_key_phrases(self, text: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """Extract key phrases using TF-IDF"""
        
        # Clean text
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=100,
            ngram_range=(1, 3),  # Unigrams, bigrams, trigrams
            stop_words='english',
            min_df=1,
            max_df=0.8
        )
        
        try:
            # For single document, we need to split into sentences
            sentences = sent_tokenize(text)
            
            if len(sentences) < 2:
                # If too few sentences, just use the whole text
                sentences = [text]
            
            # Fit TF-IDF on sentences
            tfidf_matrix = vectorizer.fit_transform(sentences)
            
            # Get feature names and scores
            feature_names = vectorizer.get_feature_names_out()
            tfidf_scores = tfidf_matrix.sum(axis=0).A1
            
            # Create phrase-score pairs
            phrase_scores = list(zip(feature_names, tfidf_scores))
            
            # Sort by score and return top_k
            phrase_scores.sort(key=lambda x: x[1], reverse=True)
            
            return phrase_scores[:top_k]
            
        except Exception as e:
            print(f"Error in TF-IDF extraction: {e}")
            return []
    
    def extract_relationships(self, text: str) -> List[Dict]:
        """Extract relationships between entities"""
        
        if not self.nlp:
            return []
        
        doc = self.nlp(text)
        relationships = []
        
        # Find patterns like "X uses Y", "X achieves Y", etc.
        patterns = [
            (r'(.*?)\s+uses\s+(.*)', 'uses'),
            (r'(.*?)\s+achieves\s+(.*)', 'achieves'),
            (r'(.*?)\s+improves\s+(.*)', 'improves'),
            (r'(.*?)\s+outperforms\s+(.*)', 'outperforms'),
            (r'(.*?)\s+based\s+on\s+(.*)', 'based_on'),
            (r'(.*?)\s+applied\s+to\s+(.*)', 'applied_to')
        ]
        
        for pattern, relation_type in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                relationships.append({
                    'subject': match[0].strip(),
                    'relation': relation_type,
                    'object': match[1].strip(),
                    'confidence': 0.7
                })
        
        return relationships
    
    def cluster_concepts(self, concepts: List[str], n_clusters: int = 5) -> Dict[str, List[str]]:
        """Cluster similar concepts together"""
        
        if len(concepts) < n_clusters:
            return {'all_concepts': concepts}
        
        try:
            # Create TF-IDF vectors for concepts
            vectorizer = TfidfVectorizer(stop_words='english')
            
            # Add context to each concept (simple approach)
            concept_docs = [f"{concept} research method algorithm technique" for concept in concepts]
            
            tfidf_matrix = vectorizer.fit_transform(concept_docs)
            
            # Perform clustering
            kmeans = KMeans(n_clusters=min(n_clusters, len(concepts)), random_state=42)
            cluster_labels = kmeans.fit_predict(tfidf_matrix)
            
            # Group concepts by cluster
            clusters = defaultdict(list)
            for i, label in enumerate(cluster_labels):
                clusters[f"cluster_{label}"].append(concepts[i])
            
            return dict(clusters)
            
        except Exception as e:
            print(f"Error clustering concepts: {e}")
            return {'all_concepts': concepts}


def extract_concepts_from_papers(papers: List[Dict]) -> Dict:
    """Extract concepts from multiple papers"""
    
    extractor = ConceptExtractor()
    all_concepts = {
        'technical_terms': defaultdict(list),
        'algorithms': defaultdict(list),
        'datasets': defaultdict(list),
        'evaluation_metrics': defaultdict(list),
        'research_methods': defaultdict(list),
        'domain_specific': defaultdict(list),
        'key_phrases': defaultdict(list),
        'relationships': defaultdict(list)
    }
    
    for paper in papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        text = f"{title} {abstract}"
        
        concepts = extractor.extract_concepts_by_category(text)
        key_phrases = extractor.extract_key_phrases(text)
        relationships = extractor.extract_relationships(text)
        
        # Organize by paper
        paper_id = paper.get('paper_id', 'unknown')
        
        for category, concept_list in concepts.items():
            all_concepts[category][paper_id] = concept_list
        
        all_concepts['key_phrases'][paper_id] = [phrase for phrase, score in key_phrases]
        all_concepts['relationships'][paper_id] = relationships
    
    return all_concepts


if __name__ == "__main__":
    # Test the concept extractor
    extractor = ConceptExtractor()
    
    sample_text = """
    This paper presents a novel deep learning approach for image classification using convolutional neural networks.
    We evaluate our method on the CIFAR-10 dataset and achieve state-of-the-art accuracy of 95.2%.
    The proposed algorithm uses gradient descent optimization with cross-validation for hyperparameter tuning.
    """
    
    concepts = extractor.extract_concepts_by_category(sample_text)
    key_phrases = extractor.extract_key_phrases(sample_text)
    
    print("Extracted Concepts:")
    for category, concept_list in concepts.items():
        print(f"{category}: {concept_list}")
    
    print("\nKey Phrases:")
    for phrase, score in key_phrases:
        print(f"{phrase}: {score:.4f}")

