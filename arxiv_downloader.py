"""
arXiv Downloader for Scientific Chatbot
Handles downloading and managing arXiv computer science papers
"""


import os
import json
import time
import arxiv
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional
from langchain_core.documents import Document


class ArxivDownloader:
    """Manages downloading and processing arXiv papers for computer science research"""
    
    def __init__(self, data_dir: str = "arxiv_papers"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.papers_dir = self.data_dir / "papers"
        self.metadata_file = self.data_dir / "metadata.json"
        self.papers_dir.mkdir(exist_ok=True)
        
        # CS categories to focus on
        self.cs_categories = [
            'cs.AI',   # Artificial Intelligence
            'cs.LG',   # Machine Learning
            'cs.CV',   # Computer Vision and Pattern Recognition
            'cs.CL',   # Computation and Language
            'cs.SE',   # Software Engineering
            'cs.NE',   # Neural and Evolutionary Computing
            'cs.OS',   # Operating Systems
            'cs.DB',   # Databases
            'cs.HC',   # Human-Computer Interaction
            'cs.CR'    # Cryptography and Security
        ]
        
        # Load existing metadata
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load existing metadata or create new"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {"papers": {}, "last_updated": None, "total_papers": 0}
    
    def _save_metadata(self):
        """Save metadata to file"""
        self.metadata["last_updated"] = datetime.now().isoformat()
        self.metadata["total_papers"] = len(self.metadata["papers"])
        
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def search_and_download_papers(
        self, 
        max_papers: int = 1000,
        date_range_days: int = 365,
        categories: Optional[List[str]] = None
    ) -> Dict[str, int]:
        """
        Search and download arXiv papers from specified categories
        
        Args:
            max_papers: Maximum number of papers to download
            date_range_days: How many days back to search
            categories: List of categories to search (defaults to CS categories)
        """
        if categories is None:
            categories = self.cs_categories
        
        results = {"downloaded": 0, "skipped": 0, "errors": 0}
        start_date = datetime.now() - timedelta(days=date_range_days)
        
        print(f"Starting download of up to {max_papers} papers from arXiv...")
        print(f"Date range: {start_date.strftime('%Y-%m-%d')} to {datetime.now().strftime('%Y-%m-%d')}")
        print(f"Categories: {', '.join(categories)}")
        
        for category in categories:
            if results["downloaded"] >= max_papers:
                break
                
            print(f"\nProcessing category: {category}")
            

            try:
                # Create search query - simplified to avoid date range issues
                search_query = f"cat:{category}"
                
                print(f"  Searching for papers in category: {category}")
                
                # Download papers
                search = arxiv.Search(
                    query=search_query,
                    max_results=min(20, max_papers - results["downloaded"]),
                    sort_by=arxiv.SortCriterion.SubmittedDate
                )
                

                print(f"  Found search object, processing papers...")
                paper_count = 0

                # Use the newer Client API
                client = arxiv.Client()
                papers_list = list(client.results(search))
                
                for paper in papers_list:
                    if results["downloaded"] >= max_papers:
                        break
                        
                    paper_count += 1
                    print(f"  Processing paper {paper_count}: {paper.title[:50]}...")
                    
                    try:
                        # Check if paper already exists
                        if paper.entry_id in self.metadata["papers"]:
                            results["skipped"] += 1
                            continue
                        
                        # Download paper
                        paper_path = self.papers_dir / f"{paper.entry_id.split('/')[-1]}.pdf"
                        paper.download_pdf(dirpath=self.papers_dir, filename=f"{paper.entry_id.split('/')[-1]}.pdf")
                        
                        # Extract metadata
                        authors = [str(author) for author in paper.authors]
                        categories_list = [str(cat) for cat in paper.categories]
                        
                        # Store metadata
                        self.metadata["papers"][paper.entry_id] = {
                            "title": paper.title,
                            "authors": authors,
                            "abstract": paper.summary,
                            "categories": categories_list,
                            "published": paper.published.isoformat(),
                            "updated": paper.updated.isoformat(),
                            "primary_category": paper.primary_category,
                            "doi": paper.doi,
                            "journal_ref": paper.journal_ref,
                            "pdf_path": str(paper_path),
                            "entry_id": paper.entry_id,

                            "links": {
                                "pdf": paper.pdf_url,
                                "abs": paper.entry_id,
                                "html": f"https://arxiv.org/abs/{paper.entry_id.split('/')[-1]}"
                            }
                        }
                        
                        results["downloaded"] += 1
                        print(f"  Downloaded {results['downloaded']}: {paper.title[:60]}...")
                        
                        # Rate limiting
                        time.sleep(0.1)
                        
                    except Exception as e:
                        print(f"  Error processing paper {paper.entry_id}: {e}")
                        results["errors"] += 1
                        
            except Exception as e:
                print(f"Error searching category {category}: {e}")
                results["errors"] += 1
        
        # Save metadata
        self._save_metadata()
        print(f"\nDownload completed:")
        print(f"  Downloaded: {results['downloaded']} papers")
        print(f"  Skipped: {results['skipped']} papers")
        print(f"  Errors: {results['errors']}")
        
        return results
    
    def get_papers_by_category(self, category: str) -> List[Dict]:
        """Get all papers from a specific category"""
        papers = []
        for paper_id, paper_data in self.metadata["papers"].items():
            if category in paper_data["categories"]:
                papers.append(paper_data)
        return papers
    
    def search_papers(self, query: str, max_results: int = 50) -> List[Dict]:
        """Search papers by title, abstract, or author"""
        query = query.lower()
        results = []
        
        for paper_id, paper_data in self.metadata["papers"].items():
            # Search in title, abstract, and authors
            searchable_text = (
                paper_data["title"].lower() + " " +
                paper_data["abstract"].lower() + " " +
                " ".join(paper_data["authors"]).lower()
            )
            
            if query in searchable_text:
                results.append(paper_data)
                
            if len(results) >= max_results:
                break
        
        return results
    
    def get_paper_by_id(self, paper_id: str) -> Optional[Dict]:
        """Get paper by arXiv ID"""
        return self.metadata["papers"].get(paper_id, None)
    
    def get_trending_papers(self, days: int = 30, max_results: int = 20) -> List[Dict]:
        """Get recently popular/updated papers"""
        cutoff_date = datetime.now() - timedelta(days=days)
        trending_papers = []
        
        for paper_id, paper_data in self.metadata["papers"].items():
            updated_date = datetime.fromisoformat(paper_data["updated"])
            if updated_date >= cutoff_date:
                trending_papers.append(paper_data)
        
        # Sort by publication date (most recent first)
        trending_papers.sort(key=lambda x: x["published"], reverse=True)
        return trending_papers[:max_results]
    
    def get_statistics(self) -> Dict:
        """Get download statistics"""
        total_papers = len(self.metadata["papers"])
        categories_count = {}
        
        for paper_id, paper_data in self.metadata["papers"].items():
            for cat in paper_data["categories"]:
                categories_count[cat] = categories_count.get(cat, 0) + 1
        
        return {
            "total_papers": total_papers,
            "categories": categories_count,
            "last_updated": self.metadata.get("last_updated"),
            "data_directory": str(self.data_dir)
        }


def download_sample_papers(max_papers: int = 100):
    """Download a sample of papers for testing"""
    downloader = ArxivDownloader("arxiv_papers")
    
    # Focus on AI and ML papers
    result = downloader.search_and_download_papers(
        max_papers=max_papers,
        categories=['cs.AI', 'cs.LG', 'cs.CV'],
        date_range_days=180
    )
    
    print(f"Downloaded {result['downloaded']} papers for testing")
    return result


if __name__ == "__main__":
    # Download sample papers
    download_sample_papers(50)
    
    # Print statistics
    downloader = ArxivDownloader("arxiv_papers")
    stats = downloader.get_statistics()
    print("\nDownload Statistics:")
    print(f"Total papers: {stats['total_papers']}")
    print(f"Categories: {stats['categories']}")

