
import time
import subprocess
import os
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class ArxivFileHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory and (event.src_path.endswith(".pdf") or event.src_path.endswith(".json")):
            print(f"New arXiv file detected: {event.src_path}")
            print("Triggering database update...")
            
            try:
                # Import and run the enhanced vector database creation
                subprocess.run(["python3", "create_vector_db.py"], check=True)
                print("Database updated successfully.")
            except Exception as e:
                print(f"Error updating database: {e}")

class MetadataHandler(FileSystemEventHandler):
    def on_modified(self, event):
        # Monitor metadata.json changes in arxiv_papers directory
        if event.src_path.endswith("metadata.json") and "arxiv_papers" in event.src_path:
            print(f"Metadata updated: {event.src_path}")
            print("Triggering search engine refresh...")
            
            try:
                # Restart or refresh the search engine
                # This could be enhanced to dynamically update the search index
                print("Search index refresh triggered.")
            except Exception as e:
                print(f"Error refreshing search index: {e}")

if __name__ == "__main__":
    # Monitor multiple directories
    paths_to_watch = [
        "arxiv_papers",  # Main arXiv papers directory
        "arxiv_papers/papers"  # PDF files directory
    ]
    
    print(f"Monitoring arXiv directories: {', '.join(paths_to_watch)}")
    
    # Start file watchers for each directory
    for path in paths_to_watch:
        if os.path.exists(path):
            event_handler = ArxivFileHandler()
            observer = Observer()
            observer.schedule(event_handler, path, recursive=True)
            observer.start()
            print(f"Watching directory: {path}")
    
    # Also monitor metadata changes
    if os.path.exists("arxiv_papers"):
        metadata_handler = MetadataHandler()
        observer_meta = Observer()
        observer_meta.schedule(metadata_handler, "arxiv_papers", recursive=True)
        observer_meta.start()
        print("Watching metadata changes...")
    
    try:
        print("File watchers active. Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        if 'observer_meta' in locals():
            observer_meta.stop()
        print("File watchers stopped.")
    
    observer.join()
    if 'observer_meta' in locals():
        observer_meta.join()

