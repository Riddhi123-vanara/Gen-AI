

"""
Create Vector Database for arXiv Scientific Chatbot
Enhanced processing with arXiv papers and concept extraction
"""

import os
import shutil
import time
import json
from typing import List, Dict
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from data_loader import load_arxiv_papers, create_concept_documents
from concept_extractor import extract_concepts_from_papers
from paper_summarizer import generate_comprehensive_summary
from arxiv_downloader import ArxivDownloader

load_dotenv()


def create_enhanced_vector_db(
    data_path="arxiv_papers", 
    max_papers=500, 
    include_concepts=True,
    include_summaries=True,
    clear_existing=True
):
    """
    Create enhanced vector database with arXiv papers, concepts, and summaries
    
    Args:
        data_path: Path to arXiv papers directory
        max_papers: Maximum number of papers to include
        include_concepts: Whether to include concept-focused documents
        include_summaries: Whether to include paper summaries
        clear_existing: Whether to clear existing database
    """
    
    print("🚀 Creating Enhanced arXiv Vector Database...")
    
    # Download sample papers if none exist
    downloader = ArxivDownloader(data_path)
    if not downloader.metadata["papers"]:
        print("No papers found. Downloading sample papers...")
        downloader.search_and_download_papers(
            max_papers=min(max_papers, 100),  # Start with smaller batch
            categories=['cs.AI', 'cs.LG', 'cs.CV'],
            date_range_days=365
        )
    
    # Load paper documents
    print(f"📚 Loading arXiv papers from {data_path}...")
    docs = load_arxiv_papers(data_path, limit=max_papers)
    
    if not docs:
        print("❌ No documents found. Please check the data path.")
        return
    
    print(f"✅ Loaded {len(docs)} paper documents")
    
    # Add concept documents if requested
    if include_concepts:
        print("🧠 Creating concept-focused documents...")
        concept_docs = create_concept_documents(data_path)
        docs.extend(concept_docs)
        print(f"✅ Added {len(concept_docs)} concept documents")
    
    # Add summary documents if requested
    if include_summaries:
        print("📝 Creating summary documents...")
        summary_docs = create_summary_documents(data_path, limit=max_papers//4)
        docs.extend(summary_docs)
        print(f"✅ Added {len(summary_docs)} summary documents")
    
    # Initialize embeddings
    print("🔧 Initializing embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    # Setup vector database
    persist_directory = "chroma_db"
    
    # Clear existing database if requested
    if clear_existing and os.path.exists(persist_directory):
        print("🗑️ Clearing existing vector database...")
        shutil.rmtree(persist_directory)
    
    print(f"📊 Building vector database with {len(docs)} documents...")
    
    # Process documents in batches
    batch_size = 20  # Increased batch size for better performance
    vectorstore = None
    
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i+batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (len(docs) - 1) // batch_size + 1
        
        print(f"🔄 Processing batch {batch_num}/{total_batches} ({len(batch)} documents)")
        
        try:
            if i == 0:
                # First batch - create new vectorstore
                vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    persist_directory=persist_directory,
                    collection_name="arxiv_papers"
                )
            else:
                # Subsequent batches - add to existing vectorstore
                vectorstore.add_documents(documents=batch)
            
            # Persist after each batch
            vectorstore.persist()
            
            # Small delay to prevent overwhelming the system
            time.sleep(1)
            
        except Exception as e:
            print(f"❌ Error processing batch {batch_num}: {e}")
            continue
    
    # Create metadata index
    create_metadata_index(docs, persist_directory)
    
    print("✅ Vector database created successfully!")
    print(f"📍 Database location: {persist_directory}")
    
    # Print summary statistics
    print_database_stats(persist_directory)
    
    return vectorstore


def create_summary_documents(data_path: str, limit: int = 50) -> List:
    """Create documents containing paper summaries"""
    
    from langchain_core.documents import Document
    
    downloader = ArxivDownloader(data_path)
    summary_docs = []
    
    # Get paper metadata
    papers = list(downloader.metadata["papers"].values())[:limit]
    
    for paper in papers:
        try:
            # Generate comprehensive summary
            summaries = generate_comprehensive_summary(paper)
            
            # Create summary document
            summary_content = f"""
Paper Title: {paper['title']}
Authors: {', '.join(paper['authors'])}

STRUCTURED SUMMARY:
{summaries['structured']}

LAYPERSON SUMMARY:
{summaries['layperson']}

TECHNICAL SUMMARY:
{summaries['technical']}

Publication Date: {paper['published']}
Categories: {', '.join(paper['categories'])}
arXiv ID: {paper['entry_id']}
"""
            

            metadata = {
                "source": "arxiv_summary",
                "paper_id": paper['entry_id'],
                "title": paper['title'],
                "authors": ', '.join(paper['authors']) if isinstance(paper['authors'], list) else str(paper['authors']),
                "summary_type": "comprehensive",
                "categories": ', '.join(paper['categories']) if isinstance(paper['categories'], list) else str(paper['categories'])
            }
            
            summary_docs.append(Document(page_content=summary_content, metadata=metadata))
            
        except Exception as e:
            print(f"Error creating summary for {paper.get('title', 'Unknown')}: {e}")
            continue
    
    return summary_docs


def create_metadata_index(docs: List, persist_directory: str):
    """Create a metadata index for better querying"""
    
    metadata_index = {
        "total_documents": len(docs),
        "document_types": {},
        "categories": {},
        "authors": {},
        "domains": {}
    }
    
    # Analyze document types and categories
    for doc in docs:
        metadata = doc.metadata
        source = metadata.get("source", "unknown")
        
        # Count document types
        metadata_index["document_types"][source] = metadata_index["document_types"].get(source, 0) + 1
        
        # Count categories
        categories = metadata.get("categories", [])
        for cat in categories:
            metadata_index["categories"][cat] = metadata_index["categories"].get(cat, 0) + 1
        
        # Count authors
        authors = metadata.get("authors", [])
        for author in authors:
            metadata_index["authors"][author] = metadata_index["authors"].get(author, 0) + 1
        
        # Count domains
        domain = metadata.get("domain", "")
        if domain:
            metadata_index["domains"][domain] = metadata_index["domains"].get(domain, 0) + 1
    
    # Save metadata index
    metadata_file = os.path.join(persist_directory, "metadata_index.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata_index, f, indent=2)
    
    print(f"📋 Created metadata index: {metadata_file}")


def print_database_stats(persist_directory: str):
    """Print statistics about the created database"""
    
    try:
        # Load metadata index
        metadata_file = os.path.join(persist_directory, "metadata_index.json")
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            print("\n📊 Database Statistics:")
            print(f"Total Documents: {metadata['total_documents']}")
            print(f"Document Types: {metadata['document_types']}")
            print(f"Top Categories: {dict(list(metadata['categories'].items())[:5])}")
            print(f"Research Domains: {metadata['domains']}")
            
        else:
            print("📊 Database created (metadata index not found)")
            
    except Exception as e:
        print(f"Error reading database stats: {e}")


def create_specialized_collections():
    """Create specialized collections for different query types"""
    
    print("🔬 Creating specialized collections...")
    
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    # Collection definitions
    collections = {
        "papers_by_domain": {
            "filter": lambda doc: doc.metadata.get("source") == "arXiv",
            "description": "All arXiv papers"
        },
        "concept_explanations": {
            "filter": lambda doc: doc.metadata.get("source") == "arXiv" and doc.metadata.get("concept"),
            "description": "Concept-focused documents for explanations"
        },
        "paper_summaries": {
            "filter": lambda doc: doc.metadata.get("source") == "arxiv_summary",
            "description": "Generated summaries of papers"
        },
        "machine_learning": {
            "filter": lambda doc: "Machine Learning" in doc.metadata.get("domain", "") or 
                               "cs.LG" in doc.metadata.get("categories", []),
            "description": "Machine Learning focused papers"
        },
        "ai_research": {
            "filter": lambda doc: "Artificial Intelligence" in doc.metadata.get("domain", "") or 
                               "cs.AI" in doc.metadata.get("categories", []),
            "description": "Artificial Intelligence papers"
        }
    }
    
    # Load all documents
    docs = load_arxiv_papers(limit=1000)
    concept_docs = create_concept_documents("arxiv_papers")
    summary_docs = create_summary_documents("arxiv_papers", limit=50)
    
    all_docs = docs + concept_docs + summary_docs
    
    # Create collections
    persist_directory = "chroma_db"
    
    for collection_name, collection_config in collections.items():
        print(f"Creating collection: {collection_name}")
        
        # Filter documents for this collection
        filtered_docs = [doc for doc in all_docs if collection_config["filter"](doc)]
        
        if not filtered_docs:
            print(f"No documents found for collection {collection_name}")
            continue
        
        # Create collection
        try:
            collection_vectorstore = Chroma.from_documents(
                documents=filtered_docs,
                embedding=embeddings,
                persist_directory=persist_directory,
                collection_name=collection_name
            )
            
            print(f"✅ Created {collection_name} with {len(filtered_docs)} documents")
            
        except Exception as e:
            print(f"❌ Error creating collection {collection_name}: {e}")


if __name__ == "__main__":
    print("🚀 Starting Enhanced Vector Database Creation...")
    
    # Create main vector database
    vectorstore = create_enhanced_vector_db(
        data_path="arxiv_papers",
        max_papers=200,
        include_concepts=True,
        include_summaries=True,
        clear_existing=True
    )
    
    # Create specialized collections
    create_specialized_collections()
    
    print("🎉 Vector database creation completed!")

