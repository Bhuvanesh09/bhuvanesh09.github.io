(function () {
  var sidebar = document.getElementById('toc-sidebar');
  if (!sidebar) return;

  var tocNav = sidebar.querySelector('#TableOfContents');
  if (!tocNav) return;

  var tocLinks = tocNav.querySelectorAll('a');
  if (!tocLinks.length) return;

  // Collect heading elements that match TOC links
  var headings = [];
  tocLinks.forEach(function (link) {
    var id = decodeURIComponent(link.getAttribute('href').slice(1));
    var el = document.getElementById(id);
    if (el) headings.push({ id: id, el: el, link: link });
  });

  if (!headings.length) return;

  // Scroll tracking
  var ticking = false;
  var OFFSET = 100; // pixels from top to consider "active"

  function updateActive() {
    var scrollY = window.scrollY || window.pageYOffset;
    var active = null;

    for (var i = 0; i < headings.length; i++) {
      var rect = headings[i].el.getBoundingClientRect();
      if (rect.top <= OFFSET) {
        active = headings[i];
      } else {
        break;
      }
    }

    // Remove all active classes
    tocLinks.forEach(function (link) {
      link.classList.remove('toc-active');
    });

    // Set active
    if (active) {
      active.link.classList.add('toc-active');
      // Auto-scroll sidebar to keep active link visible
      var linkRect = active.link.getBoundingClientRect();
      var sidebarRect = sidebar.getBoundingClientRect();
      if (linkRect.top < sidebarRect.top || linkRect.bottom > sidebarRect.bottom) {
        active.link.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }
    }

    ticking = false;
  }

  window.addEventListener('scroll', function () {
    if (!ticking) {
      requestAnimationFrame(updateActive);
      ticking = true;
    }
  });

  // Smooth-scroll on click
  tocLinks.forEach(function (link) {
    link.addEventListener('click', function (e) {
      var id = decodeURIComponent(this.getAttribute('href').slice(1));
      var target = document.getElementById(id);
      if (target) {
        e.preventDefault();
        target.scrollIntoView({ behavior: 'smooth' });
        history.pushState(null, '', '#' + id);
      }
    });
  });

  // Initial highlight
  updateActive();
})();
