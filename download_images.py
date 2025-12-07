from icrawler.builtin import BingImageCrawler
import os

animals =[
  "monkey",
  "sugar_glider",
  "raccoon",
  "skunk",
  "iguana",
  "ball_python",
  "macaw"
]

#  ["dog", "cat", "rabbit", "hamster", "guinea pig",
#            "parrot", "canary", "pigeon", "lovebird", "cockatiel",
#            "goldfish", "betta fish", "koi fish",
#            "turtle", "snake", "lizard",
#            "horse", "cow", "goat", "sheep"]

LIMIT = 500

print("⏳ Downloading dataset...\n")

for animal in animals:
    print(f"📥 {animal}")
    save_dir = f"dataset/{animal.replace(' ', '_')}"
    os.makedirs(save_dir, exist_ok=True)

    crawler = BingImageCrawler(storage={"root_dir": save_dir})
    crawler.crawl(keyword=animal, max_num=LIMIT)

print("\n✅ DONE! Dataset downloaded successfully.")
