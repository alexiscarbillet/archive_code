document.addEventListener('DOMContentLoaded', async () => {
  let bookmarks = await browser.bookmarks.getTree();
  let bookmarkDomains = extractDomains(bookmarks);
  
  // Get the total number of links and visits in the entire history
  let historyItems = await browser.history.search({text: '', startTime: 0, maxResults: 100000000});
  let totalHistoryCount = historyItems.length;
  let totalHistoryVisits = historyItems.reduce((sum, item) => sum + item.visitCount, 0);
  
  // Get the visit counts for each bookmarked domain
  let visitCounts = await countHistoryVisits(bookmarkDomains);

  displayResults(visitCounts, totalHistoryVisits, totalHistoryCount);
});


function extractDomains(bookmarks) {
  let bookmarkUrls = [];

  function extractUrls(bookmarks) {
    for (let bookmark of bookmarks) {
      if (bookmark.url) {
        bookmarkUrls.push(bookmark.url);
      }
      if (bookmark.children) {
        extractUrls(bookmark.children);
      }
    }
  }

  extractUrls(bookmarks);
  return bookmarkUrls.map(url => getDomain(url));
}

function getDomain(url) {
  let a = document.createElement('a');
  a.href = url;
  return a.hostname;
}

async function countHistoryVisits(domains) {
  let domainVisitCount = {};

  for (let domain of domains) {
    let visits = await browser.history.search({text: domain, startTime: 0});
    domainVisitCount[domain] = visits.reduce((sum, item) => sum + item.visitCount, 0);
  }

  return domainVisitCount;
}

function displayResults(visitCounts, totalHistoryVisits, totalHistoryCount) {
  let resultsDiv = document.getElementById('results');
  resultsDiv.innerHTML = '';  // Clear previous results if any

  for (let domain in visitCounts) {
    let visitPercentage = ((visitCounts[domain] / totalHistoryVisits) * 100).toFixed(2);
    let p = document.createElement('p');
    p.textContent = `${domain}: ${visitPercentage}% (${visitCounts[domain]} visits)`;
    resultsDiv.appendChild(p);
  }

  // Display total history count
  const totalHistoryCountElem = document.getElementById('totalHistoryCount');
  totalHistoryCountElem.textContent = `Calculated over ${totalHistoryCount} links in the history.`;
}
