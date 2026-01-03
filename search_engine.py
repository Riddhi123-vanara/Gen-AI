"""
Enhanced Search Engine for arXiv Scientific Papers
Provides advanced search capabilities for scientific literature
"""

import os
import json
from typing import List, Dict, Optional, Tuple
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from arxiv_downloader import ArxivDownloader
from concept_extractor import ConceptExtractor
import pandas as pd
from datetime import datetime


class ScientificSearchEngine:
    """Advanced search engine for scientific papers"""
    
    def __init__(self, persist_directory="chroma_db"):
        self.persist_directory = persist_directory
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize vector stores for different collections
        self.vector_stores = {}
        self.concept_extractor = ConceptExtractor()
        
        # Load all available collections
        self._load_collections()
    
    def _load_collections(self):
        """Load available vector store collections"""
        try:
            if os.path.exists(self.persist_directory):
                # Load main collection
                try:
                    main_store = Chroma(
                        persist_directory=self.persist_directory,
                        collection_name="arxiv_papers",
                        embedding_function=self.embeddings
                    )
                    self.vector_stores["main"] = main_store
                except:
                    pass
                
                # Load specialized collections
                specialized_collections = [
                    "papers_by_domain", "concept_explanations", "paper_summaries",
                    "machine_learning", "ai_research"
                ]
                
                for collection in specialized_collections:
                    try:
                        store = Chroma(
                            persist_directory=self.persist_directory,
                            collection_name=collection,
                            embedding_function=self.embeddings
                        )
                        self.vector_stores[collection] = store
                    except:
                        continue
                        
                print(f"Loaded {len(self.vector_stores)} vector collections")
                
        except Exception as e:
            print(f"Error loading collections: {e}")
    
    def semantic_search(self, query: str, collection: str = "main", top_k: int = 10) -> List[Dict]:
        """Perform semantic search across papers"""
        
        if collection not in self.vector_stores:
            return []
        
        try:
            retriever = self.vector_stores[collection].as_retriever(
                search_kwargs={"k": top_k}
            )
            
            docs = retriever.get_relevant_documents(query)
            
            results = []
            for doc in docs:
                result = {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "relevance_score": getattr(doc, 'score', 0.0)
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            print(f"Error in semantic search: {e}")
            return []
    
    def keyword_search(self, keywords: List[str], collection: str = "main") -> List[Dict]:
        """Perform keyword-based search"""
        
        results = []
        
        # Get all documents from collection
        if collection in self.vector_stores:
            try:
                # Get all documents
                docs = self.vector_stores[collection].get()
                
                for i, doc_content in enumerate(docs['documents']):
                    doc_metadata = docs['metadatas'][i]
                    
                    # Check if keywords appear in content or metadata
                    content_lower = doc_content.lower()
                    metadata_text = ' '.join([str(v) for v in doc_metadata.values()]).lower()
                    
                    keyword_matches = []
                    for keyword in keywords:
                        keyword_lower = keyword.lower()
                        if keyword_lower in content_lower or keyword_lower in metadata_text:
                            keyword_matches.append(keyword)
                    
                    if keyword_matches:
                        result = {
                            "content": doc_content,
                            "metadata": doc_metadata,
                            "matched_keywords": keyword_matches,
                            "match_count": len(keyword_matches)
                        }
                        results.append(result)
                
                # Sort by number of matches
                results.sort(key=lambda x: x['match_count'], reverse=True)
                
            except Exception as e:
                print(f"Error in keyword search: {e}")
        
        return results
    
    def category_filter_search(self, categories: List[str], query: str = "", collection: str = "main") -> List[Dict]:
        """Search papers by specific categories"""
        
        results = []
        
        if collection in self.vector_stores:
            try:
                # Get all documents
                docs = self.vector_stores[collection].get()
                
                for i, doc_content in enumerate(docs['documents']):
                    doc_metadata = docs['metadatas'][i]
                    
                    # Check if document belongs to any of the specified categories
                    doc_categories = doc_metadata.get('categories', [])
                    
                    category_match = any(cat in doc_categories for cat in categories)
                    
                    if category_match:
                        result = {
                            "content": doc_content,
                            "metadata": doc_metadata,
                            "matched_categories": [cat for cat in doc_categories if cat in categories]
                        }
                        results.append(result)
                
                # If query is provided, rank by relevance
                if query:
                    semantic_results = self.semantic_search(query, collection, top_k=len(results))
                    semantic_dict = {i: result for i, result in enumerate(semantic_results)}
                    
                    # Combine results
                    combined_results = []
                    for result in results:
                        # Find semantic relevance score
                        for sem_result in semantic_results:
                            if sem_result['content'] == result['content']:
                                result['relevance_score'] = sem_result.get('relevance_score', 0.0)
                                break
                        combined_results.append(result)
                    
                    # Sort by relevance score
                    combined_results.sort(key=lambda x: x.get('relevance_score', 0.0), reverse=True)
                    results = combined_results
                
            except Exception as e:
                print(f"Error in category filter search: {e}")
        
        return results
    
    def author_search(self, author_names: List[str], collection: str = "main") -> List[Dict]:
        """Search papers by specific authors"""
        
        results = []
        
        if collection in self.vector_stores:
            try:
                docs = self.vector_stores[collection].get()
                
                for i, doc_content in enumerate(docs['documents']):
                    doc_metadata = docs['metadatas'][i]
                    
                    # Check if any author matches
                    doc_authors = doc_metadata.get('authors', [])
                    
                    author_matches = []
                    for author in author_names:
                        for doc_author in doc_authors:
                            if author.lower() in doc_author.lower():
                                author_matches.append(doc_author)
                                break
                    
                    if author_matches:
                        result = {
                            "content": doc_content,
                            "metadata": doc_metadata,
                            "matched_authors": list(set(author_matches))
                        }
                        results.append(result)
                        
            except Exception as e:
                print(f"Error in author search: {e}")
        
        return results
    
    def date_range_search(self, start_date: str, end_date: str, query: str = "", collection: str = "main") -> List[Dict]:
        """Search papers within a date range"""
        
        results = []
        
        try:
            start_dt = datetime.fromisoformat(start_date.replace('Z', '+00:00'))
            end_dt = datetime.fromisoformat(end_date.replace('Z', '+00:00'))
        except Exception as e:
            print(f"Invalid date format: {e}")
            return results
        
        if collection in self.vector_stores:
            try:
                docs = self.vector_stores[collection].get()
                
                for i, doc_content in enumerate(docs['documents']):
                    doc_metadata = docs['metadatas'][i]
                    
                    # Check publication date
                    pub_date_str = doc_metadata.get('published', '')
                    if pub_date_str:
                        try:
                            pub_dt = datetime.fromisoformat(pub_date_str.replace('Z', '+00:00'))
                            
                            if start_dt <= pub_dt <= end_dt:
                                result = {
                                    "content": doc_content,
                                    "metadata": doc_metadata,
                                    "publication_date": pub_date_str
                                }
                                results.append(result)
                        except:
                            continue
                
                # Sort by publication date (most recent first)
                results.sort(key=lambda x: x.get('publication_date', ''), reverse=True)
                
                # If query provided, rank by relevance
                if query:
                    semantic_results = self.semantic_search(query, collection, top_k=len(results))
                    semantic_dict = {result['content']: result for result in semantic_results}
                    
                    for result in results:
                        if result['content'] in semantic_dict:
                            result['relevance_score'] = semantic_dict[result['content']].get('relevance_score', 0.0)
                    
                    results.sort(key=lambda x: x.get('relevance_score', 0.0), reverse=True)
                        
            except Exception as e:
                print(f"Error in date range search: {e}")
        
        return results
    
    def advanced_search(self, 
                       query: str = "",
                       keywords: List[str] = None,
                       categories: List[str] = None,
                       authors: List[str] = None,
                       start_date: str = None,
                       end_date: str = None,
                       collection: str = "main",
                       top_k: int = 20) -> Dict[str, List[Dict]]:
        """Perform advanced search with multiple criteria"""
        
        all_results = {}
        
        # Semantic search
        if query:
            all_results['semantic'] = self.semantic_search(query, collection, top_k)
        
        # Keyword search
        if keywords:
            all_results['keyword'] = self.keyword_search(keywords, collection)
        
        # Category filter search
        if categories:
            all_results['category'] = self.category_filter_search(categories, query, collection)
        
        # Author search
        if authors:
            all_results['author'] = self.author_search(authors, collection)
        
        # Date range search
        if start_date and end_date:
            all_results['date_range'] = self.date_range_search(start_date, end_date, query, collection)
        
        return all_results
    
    def get_search_suggestions(self, partial_query: str, collection: str = "main") -> List[str]:
        """Get search suggestions based on partial query"""
        
        suggestions = []
        
        if collection in self.vector_stores:
            try:
                docs = self.vector_stores[collection].get()
                
                # Extract terms from existing papers
                terms = set()
                for doc_content in docs['documents']:
                    # Extract key terms using concept extractor
                    key_terms = self.concept_extractor.extract_key_terms(doc_content, top_n=5)
                    for term, score in key_terms:
                        if partial_query.lower() in term.lower():
                            suggestions.append(term)
                
                # Remove duplicates and limit
                suggestions = list(set(suggestions))[:10]
                
            except Exception as e:
                print(f"Error getting suggestions: {e}")
        
        return suggestions
    
    def get_trending_topics(self, collection: str = "main", limit: int = 20) -> List[Dict]:
        """Get trending research topics based on recent papers"""
        
        try:
            # Get recent papers (sorted by publication date)
            if collection in self.vector_stores:
                docs = self.vector_stores[collection].get()
                
                # Sort by publication date
                docs_with_dates = []
                for i, doc_content in enumerate(docs['documents']):
                    doc_metadata = docs['metadatas'][i]
                    pub_date_str = doc_metadata.get('published', '')
                    if pub_date_str:
                        try:
                            pub_dt = datetime.fromisoformat(pub_date_str.replace('Z', '+00:00'))
                            docs_with_dates.append((pub_dt, doc_content, doc_metadata))
                        except:
                            continue
                
                # Sort by date (most recent first) and take recent papers
                docs_with_dates.sort(key=lambda x: x[0], reverse=True)
                recent_docs = docs_with_dates[:100]  # Consider last 100 papers
                
                # Extract concepts from recent papers
                recent_texts = [doc[1] for doc in recent_docs]
                
                trending_concepts = {}
                for text in recent_texts:
                    key_terms = self.concept_extractor.extract_key_terms(text, top_n=10)
                    for term, score in key_terms:
                        if term not in trending_concepts:
                            trending_concepts[term] = 0
                        trending_concepts[term] += score
                
                # Sort by frequency
                sorted_concepts = sorted(trending_concepts.items(), key=lambda x: x[1], reverse=True)
                
                return [{'concept': concept, 'score': score} for concept, score in sorted_concepts[:limit]]
                
        except Exception as e:
            print(f"Error getting trending topics: {e}")
        
        return []
    
    def get_search_statistics(self, collection: str = "main") -> Dict:
        """Get statistics about the search collection"""
        
        stats = {
            'total_documents': 0,
            'categories': {},
            'authors': {},
            'domains': {},
            'publication_years': {}
        }
        
        if collection in self.vector_stores:
            try:
                docs = self.vector_stores[collection].get()
                
                stats['total_documents'] = len(docs['documents'])
                
                # Analyze metadata
                for metadata in docs['metadatas']:
                    # Categories
                    categories = metadata.get('categories', [])
                    for cat in categories:
                        stats['categories'][cat] = stats['categories'].get(cat, 0) + 1
                    
                    # Authors
                    authors = metadata.get('authors', [])
                    for author in authors:
                        stats['authors'][author] = stats['authors'].get(author, 0) + 1
                    
                    # Domains
                    domain = metadata.get('domain', '')
                    if domain:
                        stats['domains'][domain] = stats['domains'].get(domain, 0) + 1
                    
                    # Publication years
                    pub_date = metadata.get('published', '')
                    if pub_date:
                        try:
                            year = datetime.fromisoformat(pub_date.replace('Z', '+00:00')).year
                            stats['publication_years'][year] = stats['publication_years'].get(year, 0) + 1
                        except:
                            pass
                
            except Exception as e:
                print(f"Error getting statistics: {e}")
        
        return stats


def create_search_interface():
    """Create a search interface object"""
    return ScientificSearchEngine()


if __name__ == "__main__":
    # Test the search engine
    search_engine = create_search_interface()
    
    print("Testing Scientific Search Engine...")
    
    # Test semantic search
    results = search_engine.semantic_search("machine learning neural networks", top_k=5)
    print(f"Semantic search results: {len(results)} papers found")
    
    # Test keyword search
    results = search_engine.keyword_search(["transformer", "attention"])
    print(f"Keyword search results: {len(results)} papers found")
    
    # Test trending topics
    trending = search_engine.get_trending_topics(limit=10)
    print(f"Trending topics: {trending[:3]}")
    
    # Test statistics
    stats = search_engine.get_search_statistics()
    print(f"Collection stats: {stats['total_documents']} papers")

