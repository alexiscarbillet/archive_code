document.addEventListener('DOMContentLoaded', () => {
  // Get all history items
  browser.history.search({ text: '', startTime: 0, maxResults: 10000 })
    .then(historyItems => {
      // Process the history data
      const domainCounts = {};
      historyItems.forEach(item => {
        const url = new URL(item.url);
        const domain = url.hostname;
        domainCounts[domain] = (domainCounts[domain] || 0) + 1;
      });

      // Sort the domains by visit count
      const sortedDomains = Object.entries(domainCounts).sort((a, b) => b[1] - a[1]);

      // Get the top 10 domains
      const topDomains = sortedDomains.slice(0, 10);

      // Calculate total visits for percentage calculation
      const totalVisits = topDomains.reduce((sum, domain) => sum + domain[1], 0);

      // Display the top 10 domains
      const domainsList = document.getElementById('domainsList');
      topDomains.forEach(([domain, count]) => {
        const percentage = ((count / totalVisits) * 100).toFixed(2);
        const listItem = document.createElement('li');
        
        const link = document.createElement('a');
        link.href = `https://${domain}`;
        link.target = '_blank';
        link.textContent = `${domain}: ${percentage}%`;

        listItem.appendChild(link);
        domainsList.appendChild(listItem);
      });

      // Display total history count
      const totalHistoryCount = document.getElementById('totalHistoryCount');
      totalHistoryCount.textContent = `Calculated over ${historyItems.length} links in the history.`;
    })
    .catch(error => {
      console.error('Error fetching history:', error);
    });
});
