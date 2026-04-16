---
layout: single
title: "OpenMP scheduling in SimuCell3D - 3D tissue simulations at nearly twice the speed"
date: 2026-04-16T10:00:00+05:30
last_modified_at: 2026-12-07
categories: [blog]
tags: [cpp, hpc, openmp, simucell3d, computational-biology, profiling]
excerpt: "About half the cores sat idle when I ran SimuCell3D & I wanted to test if that can be changed. My fork's v2.1.0 puts the hot loops on run-time OpenMP schedules and stores the contact grid differently. On the same cloud machines it is nearly twice as fast as a patched v1.0 and grows the benchmark tissue to 150k cells, where the patched build got to 93k and needed 1.7 times the memory."
measurement: "150k cells"
math: true
header:
  overlay_image: /images/blog/headers/simucell3d-adaptive-openmp-scheduling.jpg
  overlay_filter: 0.4
  teaser: /images/blog/headers/simucell3d-adaptive-openmp-scheduling.jpg
---

<style>
/* Scoped to this post: light hero needs a dark title instead of the theme's white */
.page__hero--overlay .page__title,
.page__hero--overlay .page__lead,
.page__hero--overlay .page__meta,
.page__hero--overlay .page__meta a { color: #13233a !important; text-shadow: none !important; }
</style>

*Rewritten in December 2026 with two cloud VM benchmarks, 480 runs in all.*

## half the cores, doing nothing

Some time ago, I started experimenting with [SimuCell3D](https://git.bsse.ethz.ch/iber/Publications/2024_runser_simucell3d) [ [Nature paper by Runser, Vetter & Iber, Nature Computational Science, 2024](https://www.nature.com/articles/s43588-024-00620-9) ] : it builds a tissue out of individual cell surfaces & gets the shape from individual cell's surface mechanics + the contacts between adjacent cells. I picked it up to learn HPC on a real SOTA scientific code base, test how far I can push the performance using coding agents & to grow bigger tissues with it. Eventually I'd like to evolve this into a interactive 3D tissue & organ simulations to play with on an Oculus headset ( for fun :D ).

So, I [forked it](https://github.com/nilesh-patil/simucell3d). The fork is on it's second [release](https://www.nilesh42.science/simucell3d/) now, `v2.1.0`. Same rented machines : the growth run that stopped at 128 cells on tagged `v1.0` now gets to 150k, which was the target I'd set.

It is also nearly twice as fast as a `v1.0` patched enough to keep running, across ~250+ experimentatl run for each hardware config. The hot loops take an OpenMP schedule at run time now & the contact grid stores its faces differently.

<figure>
<svg viewBox="0 0 720 414" role="img" aria-labelledby="fig-lead-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-lead-t">The growth run on v1.0, patched v1.0 and v2.1.0: cells over wall-clock hours</title>
<g stroke="currentColor" stroke-width="0.75" opacity="0.4" fill="none">
<path d="M76,360 L628,360"></path>
<path d="M76,360 L76,364"></path>
<path d="M214,360 L214,364"></path>
<path d="M352,360 L352,364"></path>
<path d="M490,360 L490,364"></path>
<path d="M628,360 L628,364"></path>
<path d="M64,256.4 L68,256.4"></path>
<path d="M64,160.8 L68,160.8"></path>
<path d="M64,65.1 L68,65.1"></path>
</g>
<path d="M76,65.1 L628,65.1" stroke="currentColor" stroke-width="0.75" opacity="0.45" stroke-dasharray="4 4" fill="none"></path>
<path d="M628,65.1 L628,360" stroke="currentColor" stroke-width="0.75" opacity="0.45" stroke-dasharray="4 4" fill="none"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="24">cells</text>
<text x="60" y="260.9" text-anchor="end">50k</text>
<text x="60" y="165.2" text-anchor="end">100k</text>
<text x="60" y="69.6" text-anchor="end">150k</text>
<text x="76" y="381" text-anchor="middle">0</text>
<text x="214" y="381" text-anchor="middle">12</text>
<text x="352" y="381" text-anchor="middle">24</text>
<text x="490" y="381" text-anchor="middle">36</text>
<text x="628" y="381" text-anchor="middle">48, the limit</text>
<text x="76" y="401">hours since the start of the run</text>
<text x="80" y="56.1">150,000-cell target</text>
</g>
<g stroke="currentColor" stroke-width="1" opacity="0.55" fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76.1,351.9 L76.1,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.6 L76.3,351.5 L76.3,351.4 L76.3,351.3 L76.5,351.2 L76.6,351 L76.6,350.8 L77,350.6 L77,350.4 L77.2,350.1 L77.2,350.1 L77.8,349.7 L77.9,349.3 L78.2,349 L78.8,348.8 L79.2,348.2 L80.5,347.5 L80.7,347.4 L81,346.6 L82.8,345.9 L83.1,345.6 L83.9,344.5 L85.1,344.1 L86.4,343.1 L87.4,342.4 L87.4,342.1 L89.1,341.5 L89.6,341.6 L92.1,339.5 L92.1,339.2 L94.2,338.5 L96.5,337.2 L96.5,337.2 L99,335.2 L100.8,335 L103.7,334.5 L103.7,333.5 L104.7,332.9 L105.7,331.7 L106.8,331.3 L107.9,330.7 L110.2,330.8 L112.5,329.5 L115.1,327.5 L115.1,327.3 L116.4,326.4 L119.2,325.7 L121.9,325.9 L123.3,325.2 L126.4,323 L126.4,322.3 L128.1,321.1 L131.3,320.1 L133,319.9 L134.7,320.1 L138.3,318.2 L140.2,317.6 L140.2,316.7 L142.2,315.2 L144.2,314.2 L146.2,313.6 L148.4,313.1 L150.7,313.3 L152.9,313.5 L155.3,312.7 L157.7,311.3 L157.7,310.5 L160.1,308.6 L162.5,307.3 L165,306.3 L167.5,306 L170,305.7 L172.6,305.8 L175.1,305.9 L177.6,303.9 L177.6,303.9" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76.1,351.9 L76.1,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.2,351.6 L76.3,351.5 L76.3,351.4 L76.3,351.3 L76.4,351.2 L76.6,351.1 L76.6,350.9 L76.8,350.7 L77.1,350.4 L77.2,350.2 L77.3,350.1 L77.9,349.8 L78,349.5 L78,349.4 L78.4,349 L79.3,348.4 L79.7,347.8 L79.9,347.6 L81.1,347 L81.7,346.2 L82,346.1 L83.6,345.1 L84,345.1 L85.7,344 L86.6,343.8 L87.6,342.4 L87.6,342.4 L88.1,342.3 L89.8,341.4 L91.6,340.5 L91.6,340.3 L93.7,338.7 L94.4,338.5 L95.9,338.5 L97.4,337.2 L99.2,336 L99.2,335.6 L101,334.8 L103.8,334.7 L104.8,333.5 L105.9,333.1 L105.9,332.9 L106.9,331.8 L109.1,330.7 L111.5,330.6 L112.6,330.4 L113.8,329.7 L115.1,328.2 L117.8,326.5 L119.2,325.9 L120.6,325.8 L122,325.6 L123.5,325.4 L124.9,324.9 L126.4,323.5 L129.6,321.3 L131.3,320.9 L131.3,320.6 L133,320.1 L134.7,319.8 L136.5,319.8 L138.2,319.7 L140.1,318 L142,316.7 L143.9,315.5 L146,315.1 L146,314.3 L148,313.7 L150.1,313.4 L152.3,313.3 L154.5,313.2 L156.7,312.3 L159,310.3 L161.6,308.5 L161.6,308.5" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76.1,351.9 L76.1,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.3,351.4 L76.3,351.3 L76.4,351.2 L76.6,351 L76.6,350.9 L76.9,350.6 L77,350.4 L77.2,350.1 L77.2,350.1 L77.8,349.7 L78,349.2 L78.9,348.7 L79.3,348 L80.6,347.3 L80.6,347 L81.4,346.3 L82.9,345.2 L84.9,344.1 L85.7,343.9 L87.1,342.4 L87.1,342.3 L89.7,341.5 L91,340.5 L94.3,338.8 L95.8,338.2 L99.1,335.6 L99.1,335.3 L103.6,333.1 L104.6,332.9 L104.6,332.4 L107.7,331.1 L112.2,328.8 L113.4,328.6 L117.2,326.3 L121.2,325.9 L124,324 L125.5,322.1 L130.3,320.6 L135.2,319.2 L136.9,318.6 L140.6,315.5 L144.5,314.5 L148.4,314.7 L152.5,312.1 L152.5,311.8 L157,309.1 L161.6,307.6 L166.4,307.2 L171.3,305.1 L174,304.4 L176.6,301.7 L182.2,299.9 L185.1,299.1 L190.9,299.1 L194,297.4 L200.3,295 L200.3,294.6 L200.3,293.6 L203.5,292 L206.8,290.9 L213.7,290.2 L217.2,290.1 L220.7,289.3 L228.2,284.6 L232.1,283.9 L232.1,282.9 L236.1,281.1 L240.1,280.1 L244.3,280 L248.4,280.2 L252.6,280 L256.9,277.9 L261.3,274.9 L270,270.9 L270,271" fill="none"></path>
</g>
<g stroke="currentColor" stroke-width="1.6" opacity="0.55" fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76.1,351.9 L76.1,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.3,351.2 L76.4,351.1 L76.4,350.9 L76.6,350.7 L76.8,350.5 L76.9,350.2 L76.9,350.1 L77.3,349.8 L77.4,349.4 L77.9,348.9 L78.5,348.3 L78.9,347.7 L79.6,347.6 L80,346.7 L81.7,345.8 L82,344.7 L82.3,344.6 L84.3,343.1 L84.7,342.5 L85.1,342.4 L87.3,341.4 L87.8,340.5 L88.9,339.4 L91.1,338.6 L93,337 L93.7,335.8 L96.5,335.2 L98,334.1 L98.8,332.8 L99.6,331.9 L103.1,331 L104.9,330.7 L105.9,328.6 L109,326.6 L109,326.3 L112.1,326.3 L114.4,324.2 L118.1,321.7 L118.1,321 L120.7,320.5 L123.3,320.7 L126.1,317.7 L129.1,315.8 L129.1,315.3 L132.2,314 L135.4,314.2 L138.7,311.7 L142.3,309 L142.3,308.7 L144.2,307.6 L148,306.9 L149.9,306.9 L153.8,305.1 L155.9,303.4 L160.2,300.7 L160.2,299.9 L162.5,299.3 L164.7,299 L169.3,299.2 L171.7,298 L174.1,295.7 L176.7,294.5 L176.7,293.6 L181.9,290.9 L181.9,290.5 L184.6,289.7 L187.3,289.8 L190,290 L192.8,289.7 L195.6,287.4 L198.6,284.9 L201.6,282.9 L204.7,280.8 L207.8,280 L212.2,279.2 L212.2,279.2" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76.1,351.9 L76.1,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.3,351.3 L76.5,351.1 L76.5,351 L76.6,350.7 L76.9,350.5 L77,350.2 L77,350.1 L77.5,349.8 L77.7,349.3 L78.4,348.8 L78.8,348.1 L80.1,347.2 L80.5,346.2 L82.5,345 L85,343.5 L85.9,342.4 L86.3,341.8 L87.7,341.7 L89.8,339.6 L94.2,337 L99.5,333.9 L99.5,334 L101.2,332.9 L107.7,330.1 L110.9,326.5 L116.6,325.5 L123.2,320.8 L127.4,319.9 L135.2,314.5 L141.9,313.3 L147.5,308.3 L159.6,305.1 L159.6,303.9 L171.1,299.5 L180.9,295.3 L180.9,294.6 L183.5,292.9 L194.4,290.7 L206.2,284.2 L209.3,283.4 L219,280.7 L229.3,276.3 L240.1,271.2 L255.2,269 L255.2,268.9 L267.5,260.9 L276,258.3 L289.3,257.3 L298.6,251.5 L303.4,249.3 L313.3,244.8 L323.5,243.8 L339.2,238.9 L344.8,237.1 L350.4,232.6 L361.9,230.5 L361.9,229.6 L373.7,229.4 L385.8,227 L398.7,217.9 L405.2,215.3 L418.7,213 L432.4,212.7 L446.4,207.4 L453.8,204.8 L453.8,203.5 L468.9,195.9 L476.6,194.8 L492.3,194.7 L500.2,194.6 L516.6,187.3 L525.1,182.4 L542.5,175.7 L555.3,174.2 L555.3,174.6" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76.1,351.9 L76.1,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.6 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.3,351.2 L76.5,351.1 L76.5,350.9 L76.7,350.7 L76.9,350.4 L77.1,350.1 L77.1,350.1 L77.6,349.7 L77.8,349.2 L78.7,348.6 L79,347.9 L80.2,347.1 L81.2,346.1 L82.7,344.8 L84.8,343.8 L85.2,343.3 L86.1,342.4 L87,341.6 L90.1,339.4 L93.8,337.6 L94.5,336.9 L100.8,333.8 L101.6,332.8 L103.5,331 L107.3,330 L111.6,326.5 L117.5,325.4 L121.4,321.3 L128.5,319.9 L130,317.8 L140,314.5 L143.5,313.5 L149.3,308 L157.5,307.1 L159.6,305.5 L166.4,300.3 L176.1,299.5 L181.2,295.9 L183.8,294.5 L183.8,293.8 L195,290.2 L203.8,287.5 L210.1,284.5 L213.3,281.4 L219.9,280 L230.2,278.6 L237.5,273.5 L245,270.6 L248.8,269 L256.7,269 L264.8,265.6 L273.5,259.6 L282.4,256.6 L291.5,256.6 L300.8,254.9 L305.8,253.8 L310.8,248.1 L321.2,243.1 L331.8,242 L337.1,242.7 L348,238.6 L353.8,237 L359.7,233.6 L359.7,231.6 L365.7,229.2 L378,226.6 L384.2,227.1 L396.8,225.7 L403.3,221.6 L410.1,217.3 L424,211.2 L431.1,210.2 L438.3,209.4 L438.3,209.8 L451.8,210.1" fill="none"></path>
</g>
<g>
<path d="M208.2,275.2 L216.2,283.2 M208.2,283.2 L216.2,275.2" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
<path d="M551.3,170.6 L559.3,178.6 M551.3,178.6 L559.3,170.6" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
<path d="M447.8,206.1 L455.8,214.1 M447.8,214.1 L455.8,206.1" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
<path d="M173.6,299.9 L181.6,307.9 M173.6,307.9 L181.6,299.9" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
<path d="M157.6,304.5 L165.6,312.5 M157.6,312.5 L165.6,304.5" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
<path d="M266,267 L274,275 M266,275 L274,267" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
</g>
<g style="color:var(--global-accent, currentColor)" stroke="currentColor" stroke-width="1.1" opacity="0.7" fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.8 L76,351.8 L76,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.2,351.3 L76.3,351.1 L76.3,350.9 L76.5,350.7 L76.6,350.4 L76.7,350.1 L76.7,350 L77,349.6 L77.4,349 L77.6,348.4 L78.2,347.6 L78.6,346.6 L79.4,345.4 L80.7,343.9 L81.3,342.4 L81.5,342.2 L83.2,340 L85.5,337.4 L88.4,334.2 L89.1,332.9 L89.4,332.5 L92.2,330.2 L97.1,325.5 L102.8,320.4 L103.2,319.5 L110.9,312.6 L116.2,308.2 L120.8,303.8 L129.6,298.9 L132.4,294.5 L133.4,293.2 L143.1,288.5 L150.3,280.4 L156.6,278.8 L169.9,267.4 L177.7,264.6 L183.3,258.6 L196.8,252.8 L204.1,245.5 L210.3,241 L222.7,237.2 L223.7,237 L237,225.1 L244.1,222.1 L250.5,221.1 L264,210.5 L277.1,204.1 L290.7,200.6 L297.7,193.3 L304.3,188.6 L317.5,183.8 L331.1,179.7 L344.3,168.7 L358,163.3 L369.4,160.7 L371.2,160.8 L374.8,158.6 L384.5,151 L398.2,142.4 L411.4,138.8 L424.8,136.5 L438.4,125.8 L451.9,117.1 L452.5,116.1 L465.3,112.9 L465.3,113.5 L478.8,112.1 L492.1,104.5 L505.5,94.5 L518.9,88 L532.6,85.2 L545.9,83.4 L559,75.7 L572.5,64.9 L573,64.4 L573,64.8" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.8 L76,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.2,351.3 L76.3,351.1 L76.4,350.9 L76.5,350.7 L76.6,350.4 L76.8,350.1 L76.8,350 L77,349.6 L77.3,349.1 L77.7,348.4 L78.4,347.7 L78.7,346.7 L79.8,345.5 L81.1,344.1 L81.9,342.4 L81.9,342.4 L83.8,340.3 L86.3,337.7 L89.6,334.6 L90.5,333.2 L90.8,332.9 L93.7,330.8 L99.1,326.2 L105,321.7 L105.7,320.5 L114.2,313.5 L119.5,308.7 L124.9,305.2 L134,300 L138.4,294.9 L138.8,294.5 L148.6,290.1 L156.1,282.5 L163.2,279.7 L177.6,268.9 L183.5,267.2 L192.2,262.2 L206.7,253.8 L216.9,248.5 L221.2,244.7 L235.7,238 L240.3,237.2 L250.3,229.8 L255,226 L264.7,222.1 L279.3,217.5 L293.9,206.2 L308.4,202.6 L319.8,198.6 L322.6,196.3 L337.4,185.7 L351.9,182.2 L366.5,177.8 L380.9,166.9 L383.9,164.9 L395.4,161.5 L396.4,160.7 L409.8,158.6 L424.2,151.7 L439,141.7 L453.2,136.5 L467.8,134.8 L482.2,129.4 L489,123.6 L497.1,119.1 L507.8,112.9 L511.7,111.7 L525.8,109.1 L540.5,107.2 L555,100.1 L569.8,90.5 L583.7,84.9 L598.4,80.8 L613.4,79 L628,74.1 L628,74.8" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.8 L76,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.2,351.3 L76.3,351.1 L76.4,350.9 L76.6,350.7 L76.6,350.4 L76.7,350.1 L77,350 L77,349.6 L77.6,349 L77.7,348.4 L78.4,347.6 L78.8,346.6 L79.7,345.4 L81.1,344 L81.9,342.4 L82.1,342.2 L83.9,340 L86.5,337.5 L89.8,334.2 L90.5,333.1 L90.6,332.9 L94,330.3 L99.5,325.6 L105,322.1 L106.2,319.9 L114.8,312.8 L119.5,308.8 L125.7,304.1 L134,300.4 L138.8,294.6 L139.7,293.6 L148.6,290.6 L160,280.9 L163.1,280.6 L177.6,269.7 L188.4,265.2 L192.2,261 L206.7,254.8 L217.6,246.1 L221.2,243.9 L235.6,239.6 L239.8,237.1 L250.3,228.1 L264.8,223 L264.8,223.3 L279.2,214.6 L293.7,206.3 L308.3,203.7 L320.1,194.5 L322.9,192.7 L337.2,185.8 L352,183.1 L366.2,173 L380.6,164.9 L395.5,161.7 L398.5,160.7 L402.6,160.1 L409.9,157.1 L424.2,146.8 L439.2,139.8 L453.7,136.9 L467.9,133.4 L482.5,123.1 L490,117.8 L497,115 L500.8,112.9 L511.2,111.4 L525.7,109.3 L540.5,103.3 L555.3,93.5 L569.5,86.2 L584,82.3 L598.8,80.5 L613.2,76.4 L628,66.6 L628,67.2" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.8 L76,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.2,351.3 L76.4,351.1 L76.4,350.9 L76.5,350.7 L76.6,350.4 L76.7,350.1 L76.8,350 L77,349.6 L77.3,349.1 L77.7,348.5 L78.5,347.7 L78.7,346.8 L79.7,345.6 L81.2,344.2 L81.9,342.5 L81.9,342.4 L83.8,340.4 L86.3,337.9 L89.7,334.9 L90.8,332.9 L90.9,332.8 L94,331.1 L99.5,326.5 L105.8,321.4 L106.3,321 L115.2,314.2 L120.7,308 L126.2,305.9 L135.6,298.9 L140,295.9 L140.9,294.5 L150.5,289.3 L157.7,283.6 L165.4,278.9 L180.2,269.1 L180.4,268.7 L195.2,262.9 L210.1,252.8 L219,250.5 L225.1,244.6 L237.8,237.2 L239.9,237.2 L254.9,229.6 L256.1,228.2 L269.6,220.7 L284.8,217.7 L299.7,205.7 L312.6,201.2 L314.5,201.3 L329.5,196.3 L344.5,185 L359.2,180.8 L374,178.2 L386.1,168 L389.1,166.9 L401.7,160.7 L403.8,160.6 L418.9,158.7 L434,151.8 L448.9,141.8 L463.8,136.5 L478.7,134.3 L493.3,128 L493.3,128.6 L508.3,118.8 L519.9,112.8 L523.2,112.6 L538.3,109.7 L553.1,107.3 L567.7,99 L582.8,90.1 L598,83.7 L612.8,81.2 L627.9,79.1 L627.9,79.8" fill="none"></path>
</g>
<g style="color:var(--global-accent, currentColor)" stroke="currentColor" stroke-width="2" fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.8 L76,351.8 L76,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.1,351.5 L76.2,351.4 L76.2,351.3 L76.3,351.2 L76.3,351 L76.3,350.8 L76.5,350.5 L76.5,350.2 L76.6,350.1 L76.8,349.8 L76.9,349.3 L77.2,348.7 L77.5,348 L78,347.1 L78.7,346.1 L79.1,344.8 L80.1,343.2 L80.4,342.4 L81.5,341.3 L83.3,339 L84.7,336.1 L84.9,336.1 L87.1,332.9 L87.2,332.7 L90.2,328.5 L93.9,324.4 L94.3,323.5 L99.7,317.2 L102.9,316 L106.6,309.7 L111.8,305.5 L116.2,300.6 L120.8,296.7 L122.1,294.6 L129.8,290.2 L130.2,289.4 L138.7,280.4 L144.5,275.9 L147.7,271.3 L156.7,267.8 L162.9,259.3 L165.7,256.4 L174.6,253.9 L183.4,243.6 L188.9,239.4 L192.5,238.9 L196.7,237.2 L201.4,231.9 L210.3,224.3 L219.4,221.6 L226.2,214.9 L228.2,213 L237.3,206.1 L246.2,203.5 L255.3,196.5 L264,188.3 L269,185.2 L273.1,184.4 L282.2,182.4 L291.2,173.5 L299.9,166.3 L308.9,162.4 L316.3,160.7 L318.1,160.6 L327,153.2 L330.8,149.1 L335.9,145.5 L344.8,140.1 L353.9,137.8 L362.8,135.8 L371.9,127.5 L380.9,119.8 L389.6,115.3 L394.8,112.9 L398.5,112.5 L407.6,111.1 L416.8,105.2 L416.8,106" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.2,351.3 L76.3,351.1 L76.3,350.9 L76.5,350.6 L76.5,350.3 L76.6,350.1 L76.7,350 L76.9,349.5 L77.3,349 L77.5,348.4 L78.1,347.6 L78.5,346.6 L79.3,345.4 L80.5,343.9 L81.1,342.4 L81.3,342.2 L82.9,340 L85,337.3 L87.9,334.1 L88.7,332.9 L89.2,332.3 L91.7,330.2 L96.3,325.4 L102.3,319.6 L102.4,319.4 L109.9,312.5 L115.6,307.8 L119.5,303.7 L128.8,298.1 L130.7,294.6 L131.8,293.2 L142.1,287.6 L148.2,280.3 L155.4,278.8 L168.5,267.1 L175.7,264.6 L181.8,257.9 L195.1,252.4 L202.2,245.1 L208.1,240.5 L218.8,237.2 L221.4,236.3 L234.6,224.3 L239.4,221.8 L248,220.8 L261,210.2 L274.3,202.9 L287.7,199 L293.7,193 L300.9,187.3 L314.1,182.2 L327.3,178.6 L340.4,167.6 L351.9,160.7 L353.6,160.6 L364.7,158.4 L366.9,158.4 L380.2,149.7 L393.5,140.5 L406.8,135.8 L419.9,133.7 L433,124.9 L444.9,115.9 L446,115.9 L451,112.8 L459.4,110.7 L472.5,108.1 L485.9,102.8 L499.2,92.9 L512.2,85.7 L525.5,81.5 L539,79 L552.1,74.6 L564.2,64.9 L565.6,64 L565.6,64.8" fill="none"></path>
<path d="M76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,352 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.9 L76,351.8 L76.1,351.8 L76.1,351.8 L76.1,351.7 L76.1,351.7 L76.1,351.6 L76.2,351.5 L76.2,351.4 L76.2,351.3 L76.3,351.1 L76.3,350.9 L76.5,350.6 L76.6,350.4 L76.6,350.1 L76.8,350 L76.9,349.5 L77.4,349 L77.5,348.3 L78.1,347.5 L78.4,346.6 L79.2,345.4 L80.5,343.9 L81,342.4 L81.2,342.2 L82.8,340 L85,337.4 L87.8,334.2 L88.6,332.9 L89.8,332.1 L91.5,330.2 L96.1,325.3 L101.9,319.5 L103.7,316.8 L109.3,312.5 L117.7,305.5 L118.6,303.8 L129.9,294.5 L130.9,293.2 L131.5,292.7 L145.4,282.2 L147.3,280.4 L159.2,272.5 L173.1,265.9 L174.2,264.6 L187,254.2 L200.4,245.3 L200.8,245.1 L214.9,238.2 L218.6,237.2 L228.7,227.7 L239.7,222 L242.5,222 L256.4,212.5 L270.3,204.3 L284.2,201 L291.1,193.3 L297.9,188.1 L311.9,183.7 L325.7,178.5 L339.5,166.7 L353.5,162.2 L358.7,160.7 L367.4,158.4 L367.4,159 L381.5,147.3 L395.2,139.6 L408.9,137.1 L422.9,131.1 L436.6,120.3 L443.6,116 L450.6,113.8 L451.7,112.9 L464.5,111.3 L478.2,106.1 L492.3,95.9 L506.3,88 L519.8,83.9 L533.7,81.9 L548,74.8 L560.7,65.1 L562,64.2 L562,64.9" fill="none"></path>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="573" cy="64.8" r="2.8" fill="currentColor" stroke="none"></circle>
<circle cx="565.6" cy="64.8" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="562" cy="64.9" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="628" cy="74.8" r="2.8" fill="currentColor" stroke="none"></circle>
<circle cx="628" cy="67.2" r="2.8" fill="currentColor" stroke="none"></circle>
<circle cx="628" cy="79.8" r="2.8" fill="currentColor" stroke="none"></circle>
<path d="M416.8,106 L435.6,106" stroke="currentColor" stroke-width="1.5" stroke-dasharray="2 3.5" stroke-linecap="round" fill="none"></path>
<circle cx="440.1" cy="106" r="4" fill="none" stroke="currentColor" stroke-width="1.6"></circle>
</g>
<path d="M71.7,347.4 L80.5,356.2 M71.7,356.2 L80.5,347.4" stroke="currentColor" stroke-width="1.9" fill="none" stroke-linecap="round"></path>
<path d="M84.1,348.8 L107.1,342.8" stroke="currentColor" stroke-width="0.75" opacity="0.5" fill="none"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="112.1" y="345.8" text-anchor="start" font-size="14.5"><tspan font-weight="600">v1.0</tspan><tspan dx="7" font-size="13" fill-opacity="0.65">stopped at 128 cells, within seconds</tspan></text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="551" y="56.1" text-anchor="end" font-size="14.5"><tspan font-weight="600" fill-opacity="0">v2.1.0</tspan><tspan dx="7" font-size="13" fill-opacity="0.65">got there in 42 hours at 16 threads</tspan></text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="551" y="56.1" text-anchor="end" font-size="14.5"><tspan font-weight="600">v2.1.0</tspan><tspan dx="7" font-size="13" fill-opacity="0">got there in 42 hours at 16 threads</tspan></text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="637" y="78.5">8 threads</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="445.1" y="96" text-anchor="end">one run hung at 129,000 cells</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="346.2" y="281.2" font-weight="600">patched v1.0</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="346.2" y="299.2">six runs, each stopped between</text>
<text x="346.2" y="316.2">23,000 and 93,000 cells</text>
</g>
<g stroke="currentColor" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-linejoin="round">
<path d="M555.3,68.1 L555.3,165.6"></path>
<path d="M551.8,73.6 L555.3,68.1 L558.8,73.6"></path>
<path d="M551.8,160.1 L555.3,165.6 L558.8,160.1"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="15" text-anchor="end" fill="currentColor" stroke="none">
<text x="546.3" y="145.6" font-weight="600">1.6 times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="546.3" y="163.6" text-anchor="end">as far</text>
</g>
</svg>
<figcaption>Cells over hours on the growth run at a time step of 2.5e-8 s. Seven runs of v2.1.0 and six of a v1.0 with two crash fixes ported back, each of those six ending at a cross. The tagged v1.0 is the single cross at the origin and the open ring is the v2.1.0 run that hung.</figcaption>
</figure>

## the short version

In first wave of experiments, `v1.0` crashed and stopped too early to time. It needed porting of two crash fixes back into it from my fork [ one for the cells' local ids, one for face winding : the order of a triangle's corners, which decides which way it faces ] & built that as well. The patched build was NOT a release [ but "static" mode can be used in `v2.1`, to get a slighltly modified stable version of `v1.0` ]. I made it so `v1.0`'s code would run far enough to be measured, and every speed / memory comparison below is with that patched build.

<figure>
<svg viewBox="0 0 720 451" role="img" aria-labelledby="fig-mult-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-mult-t">v2.1.0 in multiples of v1.0</title>
<path d="M232,36 L232,435" stroke="currentColor" stroke-width="0.75" opacity="0.5" fill="none"></path>
<path d="M344,36 L344,435" stroke="currentColor" stroke-width="0.75" opacity="0.18" fill="none"></path>
<path d="M456,36 L456,435" stroke="currentColor" stroke-width="0.75" opacity="0.18" fill="none"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="16" y="24" text-anchor="start" font-size="14.5"><tspan font-weight="600" fill-opacity="0">v2.1.0</tspan><tspan dx="6" font-size="13" fill-opacity="0.65">in multiples of v1.0</tspan></text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="16" y="24" text-anchor="start" font-size="14.5"><tspan font-weight="600">v2.1.0</tspan><tspan dx="6" font-size="13" fill-opacity="0">in multiples of v1.0</tspan></text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" text-anchor="middle" fill="currentColor" stroke="none">
<text x="232" y="24">the same</text>
<text x="344" y="24">twice</text>
<text x="456" y="24">three times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="16" y="66">how far</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="16" y="84">150k cells in the growth run</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,58 L301.4,58 L301.4,65 L232,65 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="310.4" y="66.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">1.6 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">patched v1.0: 93k cells</tspan></text>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,78 L472,78 L468,85 L232,85 z" fill="currentColor" stroke="none"></path>
<path d="M479,78 L492,78 L492,85 L475,85 z" fill="currentColor" stroke="none"></path>
<path d="M492,74 L504,81.5 L492,89 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="513" y="86.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">about 1,000 times</tspan></text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="513" y="103.5">v1.0: 128 cells, same time step</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="16" y="133">how fast, the growth run</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="16" y="151">12½ hours to 60k cells</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,134 L334.5,134 L334.5,141 L232,141 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="343.5" y="142.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">1.9 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">patched v1.0: 24 hours</tspan></text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="16" y="185">how fast, a small tissue</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="16" y="203">vesicle of 432 cells in 5½ hours</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,186 L444.9,186 L444.9,193 L232,193 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="453.9" y="194.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">2.9 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">patched v1.0: 15½ hours</tspan></text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="16" y="237">cores kept busy</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="16" y="255">78% of 8 cores in the growth run</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,238 L307.3,238 L307.3,245 L232,245 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="316.3" y="246.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">1.7 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">patched v1.0: 47%</tspan></text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="16" y="289">memory</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="16" y="307">8 GiB at 60,000 cells</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,290 L312.7,290 L312.7,297 L232,297 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="321.7" y="298.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">1.7 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">patched v1.0: 14 GiB</tspan></text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="16" y="341">cases finished</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="16" y="359">17 of 20</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,333 L358,333 L358,340 L232,340 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="367" y="341.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">2.1 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">patched v1.0: 8</tspan></text>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,353 L437.3,353 L437.3,360 L232,360 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="446.3" y="361.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">2.8 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">v1.0: 6</tspan></text>
</g>
<path d="M16,374 L704,374" stroke="currentColor" stroke-width="0.75" opacity="0.3" fill="none"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="16" y="407">tests</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="16" y="425">340 registered</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<path d="M232,408 L422.2,408 L422.2,415 L232,415 z" fill="currentColor" stroke="none"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="431.2" y="416.5" text-anchor="start" font-size="14.5"><tspan font-weight="600">2.7 times</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">v1.0: 126</tspan></text>
</g>
</svg>
<figcaption>v2.1.0 in multiples of v1.0, tagged or patched as each bar says.</figcaption>
</figure>

| | tagged `v1.0` | patched `v1.0` | release `v2.1.0` |
|---|---|---|---|
| how far the growth run got, best run | 128 cells (170 at a smaller time step) | 93k cells | 150k cells, my target |
| hours to 60k cells, 16 threads, two runs each | stopped long before | 23.4-24.2 h | 12.4 h |
| memory at 60k cells, 16 threads, two runs each | stopped long before | 13-14 GiB | 8.0 GiB |
| cases finished of 20, 8 threads ( 2 runs)  | 6 | 8 | 17 |
| runs that stopped on an error or hung, both rounds | 30 of 43 | 48 of 83 | 1 of 88 |

## the machines and the runs

Everything ran on GCP `c2-standard-16` machines, one independent VM for each sim. In November I did ~250 runs with 8 threads & another 250 in December with 16 threads, same machine type. Both rounds used the same binaries [ g++ `10.2.1`, CMake Release build ] and my sim orchestrator harness pinned the threads the same way for every build.

The growth run is a benchmark file that ships with `v1.0`, from the original project : a single cell grows & divides. The file has no cell limit, so my harness stopped a run at 150k cells or after 48 hours, whichever comes first. I ran it at four time steps, first on shipped `1e-7` s and then half, quarter & eighth of that. The half and the eighth only got three-hour runs. The long runs I compare all use the quarter [ `2.5e-8` s ], which means four times the iterations for the same simualted time.

## what is being simulated

A cell in SimuCell3D is a closed surface of triangles, nothing is meshed inside it. The corners are nodes and each node carries a position, a momentum & an equal share of its cell's mass. Early in the growth run a cell has 121 nodes and 238 triangles. That count isn't a setting : you give `min_edge_length` and the refiner keeps every edge between 1x-3x of that.

<figure>
<svg viewBox="0 0 720 312" role="img" aria-labelledby="fig-mesh-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-mesh-t">A cell is a closed surface of triangles</title>
<g opacity="0.5">
<path d="M459.9,132 L475,193.5 L429,158.3 z M439.8,54.9 L429,111.8 L429.2,84.5 z M548.3,65.2 L570.2,111.6 L507.5,86 z M570.2,111.6 L520.4,141.2 L507.5,86 z M459.9,132 L520.4,141.2 L475,193.5 z M439.8,54.9 L444.6,92.4 L429,111.8 z M444.6,92.4 L429,158.3 L429,111.8 z" fill="currentColor" fill-opacity="0.02" stroke="none"></path>
<path d="M429,166.3 L440.3,219.5 L429,204.3 z M429,166.3 L429,158.3 L440.3,219.5 z M440.3,219.5 L429,158.3 L475,193.5 z M576.6,171.8 L520.4,141.2 L570.2,111.6 z M548.3,65.2 L539.1,38.1 L596.7,83.2 z M548.3,65.2 L596.7,83.2 L570.2,111.6 z M520.4,141.2 L539.8,216.1 L475,193.5 z" fill="currentColor" fill-opacity="0.04" stroke="none"></path>
<path d="M495.8,232.8 L479.9,240.4 L440.3,219.5 z M495.8,232.8 L541.1,241.5 L479.9,240.4 z M574.2,222.8 L541.1,241.5 L584.6,214.4 z M495.8,232.8 L539.8,216.1 L541.1,241.5 z M576.6,171.8 L584.6,214.4 L539.8,216.1 z M541.1,241.5 L539.8,216.1 L584.6,214.4 z M495.8,232.8 L440.3,219.5 L475,193.5 z M611.4,115.1 L610.3,147 L596.7,83.2 z M576.6,171.8 L570.2,111.6 L610.3,147 z M596.7,83.2 L610.3,147 L570.2,111.6 z M576.6,171.8 L539.8,216.1 L520.4,141.2 z M495.8,232.8 L475,193.5 L539.8,216.1 z M576.6,171.8 L610.3,147 L584.6,214.4 z M610.3,147 L608.5,174.4 L584.6,214.4 z" fill="currentColor" fill-opacity="0.06" stroke="none"></path>
<path d="M439.8,54.9 L429,111.8 M439.8,54.9 L444.6,92.4 M439.8,54.9 L491.5,52.5 M548.3,65.2 L570.2,111.6 M548.3,65.2 L507.5,86 M548.3,65.2 L491.5,52.5 M548.3,65.2 L539.1,38.1 M548.3,65.2 L596.7,83.2 M459.9,132 L429,158.3 M459.9,132 L475,193.5 M459.9,132 L520.4,141.2 M459.9,132 L507.5,86 M459.9,132 L444.6,92.4 M495.8,232.8 L440.3,219.5 M495.8,232.8 L479.9,240.4 M495.8,232.8 L541.1,241.5 M495.8,232.8 L539.8,216.1 M495.8,232.8 L475,193.5 M576.6,171.8 L539.8,216.1 M576.6,171.8 L584.6,214.4 M576.6,171.8 L570.2,111.6 M576.6,171.8 L520.4,141.2 M576.6,171.8 L610.3,147 M429,166.3 L440.3,219.5 M440.3,219.5 L429,158.3 M440.3,219.5 L475,193.5 M541.1,241.5 L539.8,216.1 M541.1,241.5 L584.6,214.4 M539.8,216.1 L584.6,214.4 M539.8,216.1 L475,193.5 M539.8,216.1 L520.4,141.2 M584.6,214.4 L610.3,147 M429,158.3 L475,193.5 M429,158.3 L444.6,92.4 M475,193.5 L520.4,141.2 M429,111.8 L444.6,92.4 M570.2,111.6 L520.4,141.2 M570.2,111.6 L507.5,86 M570.2,111.6 L596.7,83.2 M570.2,111.6 L610.3,147 M520.4,141.2 L507.5,86 M507.5,86 L444.6,92.4 M507.5,86 L491.5,52.5 M444.6,92.4 L491.5,52.5 M491.5,52.5 L491.9,38.5 M491.5,52.5 L539.1,38.1 M596.7,83.2 L610.3,147" stroke="currentColor" stroke-width="1" fill="none" opacity="0.7" stroke-linecap="round"></path>
<path d="M574.2,222.8 L541.1,241.5 M574.2,222.8 L584.6,214.4 M439.8,54.9 L429.2,84.5 M439.8,54.9 L491.9,38.5 M611.4,115.1 L596.7,83.2 M611.4,115.1 L610.3,147 M429,166.3 L429,204.3 M429,166.3 L429,158.3 M429,204.3 L440.3,219.5 M440.3,219.5 L479.9,240.4 M479.9,240.4 L541.1,241.5 M584.6,214.4 L608.5,174.4 M429,158.3 L429,111.8 M429.2,84.5 L429,111.8 M608.5,174.4 L610.3,147 M491.9,38.5 L539.1,38.1 M539.1,38.1 L596.7,83.2" stroke="currentColor" stroke-width="1.2" fill="none" stroke-linecap="round"></path>
<g fill="currentColor" stroke="none">
<circle cx="574.2" cy="222.8" r="1.7"></circle>
<circle cx="439.8" cy="54.9" r="1.7"></circle>
<circle cx="548.3" cy="65.2" r="1.7"></circle>
<circle cx="459.9" cy="132" r="1.7"></circle>
<circle cx="495.8" cy="232.8" r="1.7"></circle>
<circle cx="611.4" cy="115.1" r="1.7"></circle>
<circle cx="576.6" cy="171.8" r="1.7"></circle>
<circle cx="429" cy="166.3" r="1.7"></circle>
<circle cx="429" cy="204.3" r="1.7"></circle>
<circle cx="440.3" cy="219.5" r="1.7"></circle>
<circle cx="479.9" cy="240.4" r="1.7"></circle>
<circle cx="541.1" cy="241.5" r="1.7"></circle>
<circle cx="539.8" cy="216.1" r="1.7"></circle>
<circle cx="584.6" cy="214.4" r="1.7"></circle>
<circle cx="429" cy="158.3" r="1.7"></circle>
<circle cx="475" cy="193.5" r="1.7"></circle>
<circle cx="429.2" cy="84.5" r="1.7"></circle>
<circle cx="429" cy="111.8" r="1.7"></circle>
<circle cx="608.5" cy="174.4" r="1.7"></circle>
<circle cx="570.2" cy="111.6" r="1.7"></circle>
<circle cx="520.4" cy="141.2" r="1.7"></circle>
<circle cx="507.5" cy="86" r="1.7"></circle>
<circle cx="444.6" cy="92.4" r="1.7"></circle>
<circle cx="491.5" cy="52.5" r="1.7"></circle>
<circle cx="491.9" cy="38.5" r="1.7"></circle>
<circle cx="539.1" cy="38.1" r="1.7"></circle>
<circle cx="596.7" cy="83.2" r="1.7"></circle>
<circle cx="610.3" cy="147" r="1.7"></circle>
</g>
</g>
<path d="M297.5,111.9 L335.2,170.4 L254.6,166.8 z M202.9,86.8 L201,150.9 L178.4,119.2 z M329,23 L370.7,17.2 L390.7,44.7 z M424,97.2 L373.5,104.9 L390.7,44.7 z M390.7,44.7 L373.5,104.9 L318.3,55.4 z M329,23 L260.3,31.2 L295.5,20.6 z M329,23 L295.5,20.6 L370.7,17.2 z M297.5,111.9 L373.5,104.9 L335.2,170.4 z M224.2,205.9 L201,150.9 L254.6,166.8 z M202.9,86.8 L178.4,119.2 L218.4,60.2 z" fill="currentColor" fill-opacity="0.03" stroke="none"></path>
<path d="M224.2,205.9 L254.6,166.8 L292.4,222.2 z M292.4,222.2 L254.6,166.8 L335.2,170.4 z M224.2,205.9 L201.2,199.3 L201,150.9 z M201.2,199.3 L178.4,119.2 L201,150.9 z M424,97.2 L411.4,165.6 L373.5,104.9 z M373.5,104.9 L411.4,165.6 L335.2,170.4 z" fill="currentColor" fill-opacity="0.06" stroke="none"></path>
<path d="M358.8,224.5 L410.5,218.7 L336.8,259.5 z M336.8,259.5 L410.5,218.7 L381.7,242.3 z M224.2,205.9 L260.6,246.3 L201.2,199.3 z M307.2,256.1 L260.6,246.3 L336.8,259.5 z M224.2,205.9 L292.4,222.2 L260.6,246.3 z M358.8,224.5 L336.8,259.5 L292.4,222.2 z M260.6,246.3 L292.4,222.2 L336.8,259.5 z M424,192.6 L410.5,218.7 L424,147 z M358.8,224.5 L411.4,165.6 L410.5,218.7 z M424,97.2 L424,147 L411.4,165.6 z M410.5,218.7 L411.4,165.6 L424,147 z M358.8,224.5 L292.4,222.2 L335.2,170.4 z M424,97.2 L390.7,44.7 L424,82.8 z M370.7,17.2 L424,82.8 L390.7,44.7 z M358.8,224.5 L335.2,170.4 L411.4,165.6 z" fill="currentColor" fill-opacity="0.09" stroke="none"></path>
<path d="M297.5,111.9 L254.6,166.8 M297.5,111.9 L335.2,170.4 M297.5,111.9 L373.5,104.9 M297.5,111.9 L318.3,55.4 M297.5,111.9 L242.1,79.7 M329,23 L370.7,17.2 M329,23 L390.7,44.7 M329,23 L318.3,55.4 M329,23 L260.3,31.2 M329,23 L295.5,20.6 M424,97.2 L411.4,165.6 M424,97.2 L390.7,44.7 M424,97.2 L373.5,104.9 M202.9,86.8 L178.4,119.2 M202.9,86.8 L201,150.9 M202.9,86.8 L242.1,79.7 M202.9,86.8 L260.3,31.2 M202.9,86.8 L218.4,60.2 M224.2,205.9 L201.2,199.3 M224.2,205.9 L260.6,246.3 M224.2,205.9 L292.4,222.2 M224.2,205.9 L254.6,166.8 M224.2,205.9 L201,150.9 M358.8,224.5 L336.8,259.5 M358.8,224.5 L410.5,218.7 M358.8,224.5 L292.4,222.2 M358.8,224.5 L411.4,165.6 M358.8,224.5 L335.2,170.4 M336.8,259.5 L410.5,218.7 M336.8,259.5 L260.6,246.3 M336.8,259.5 L292.4,222.2 M410.5,218.7 L411.4,165.6 M410.5,218.7 L424,147 M201.2,199.3 L201,150.9 M260.6,246.3 L292.4,222.2 M292.4,222.2 L254.6,166.8 M292.4,222.2 L335.2,170.4 M411.4,165.6 L424,147 M411.4,165.6 L335.2,170.4 M411.4,165.6 L373.5,104.9 M254.6,166.8 L335.2,170.4 M254.6,166.8 L201,150.9 M254.6,166.8 L242.1,79.7 M335.2,170.4 L373.5,104.9 M178.4,119.2 L201,150.9 M201,150.9 L242.1,79.7 M370.7,17.2 L390.7,44.7 M424,82.8 L390.7,44.7 M390.7,44.7 L373.5,104.9 M390.7,44.7 L318.3,55.4 M373.5,104.9 L318.3,55.4 M318.3,55.4 L242.1,79.7 M318.3,55.4 L260.3,31.2 M242.1,79.7 L260.3,31.2" stroke="currentColor" stroke-width="1" fill="none" opacity="0.7" stroke-linecap="round"></path>
<path d="M307.2,256.1 L336.8,259.5 M307.2,256.1 L260.6,246.3 M424,97.2 L424,147 M424,97.2 L424,82.8 M424,192.6 L410.5,218.7 M424,192.6 L424,147 M336.8,259.5 L381.7,242.3 M410.5,218.7 L381.7,242.3 M201.2,199.3 L260.6,246.3 M201.2,199.3 L178.4,119.2 M178.4,119.2 L218.4,60.2 M370.7,17.2 L424,82.8 M370.7,17.2 L295.5,20.6 M260.3,31.2 L218.4,60.2 M260.3,31.2 L295.5,20.6" stroke="currentColor" stroke-width="1.2" fill="none" stroke-linecap="round"></path>
<g fill="currentColor" stroke="none">
<circle cx="307.2" cy="256.1" r="1.9"></circle>
<circle cx="297.5" cy="111.9" r="1.9"></circle>
<circle cx="329" cy="23" r="1.9"></circle>
<circle cx="424" cy="97.2" r="1.9"></circle>
<circle cx="424" cy="192.6" r="1.9"></circle>
<circle cx="202.9" cy="86.8" r="1.9"></circle>
<circle cx="224.2" cy="205.9" r="1.9"></circle>
<circle cx="358.8" cy="224.5" r="1.9"></circle>
<circle cx="336.8" cy="259.5" r="1.9"></circle>
<circle cx="410.5" cy="218.7" r="1.9"></circle>
<circle cx="381.7" cy="242.3" r="1.9"></circle>
<circle cx="201.2" cy="199.3" r="1.9"></circle>
<circle cx="260.6" cy="246.3" r="1.9"></circle>
<circle cx="292.4" cy="222.2" r="1.9"></circle>
<circle cx="411.4" cy="165.6" r="1.9"></circle>
<circle cx="424" cy="147" r="1.9"></circle>
<circle cx="254.6" cy="166.8" r="1.9"></circle>
<circle cx="335.2" cy="170.4" r="1.9"></circle>
<circle cx="178.4" cy="119.2" r="1.9"></circle>
<circle cx="201" cy="150.9" r="1.9"></circle>
<circle cx="370.7" cy="17.2" r="1.9"></circle>
<circle cx="424" cy="82.8" r="1.9"></circle>
<circle cx="390.7" cy="44.7" r="1.9"></circle>
<circle cx="373.5" cy="104.9" r="1.9"></circle>
<circle cx="318.3" cy="55.4" r="1.9"></circle>
<circle cx="242.1" cy="79.7" r="1.9"></circle>
<circle cx="260.3" cy="31.2" r="1.9"></circle>
<circle cx="218.4" cy="60.2" r="1.9"></circle>
<circle cx="295.5" cy="20.6" r="1.9"></circle>
</g>
<g>
<path d="M224.2,205.9 L292.4,222.2 L260.6,246.3 z" fill="currentColor" fill-opacity="0.3" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"></path>
<path d="M254.6,166.8 L201,150.9" stroke-width="3.2" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round"></path>
<circle cx="254.6" cy="166.8" r="3" fill="currentColor" stroke="none"></circle>
<circle cx="201" cy="150.9" r="3" fill="currentColor" stroke="none"></circle>
<circle cx="242.1" cy="79.7" r="4.4" fill="currentColor" stroke="none"></circle>
<circle cx="242.1" cy="79.7" r="8.5" fill="none" stroke="currentColor" stroke-width="1.5"></circle>
<path d="M144,70.7 L231.1,78.7 M144,151.9 L221.8,157.9 M144,225.8 L256.1,224.8" stroke-width="0.75" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round"></path>
<circle cx="259.1" cy="224.8" r="1.8" fill="currentColor" stroke="none"></circle>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="136" y="75.7" font-size="16" text-anchor="end">node</text>
<text x="136" y="93.7" font-size="13" text-anchor="end" opacity="0.65">a corner point</text>
<text x="136" y="156.9" font-size="16" text-anchor="end">edge</text>
<text x="136" y="174.9" font-size="13" text-anchor="end" opacity="0.65">joins two nodes</text>
<text x="136" y="230.8" font-size="16" text-anchor="end">face</text>
<text x="136" y="248.8" font-size="13" text-anchor="end" opacity="0.65">one triangle</text>
<text x="304" y="285.5" font-size="13" text-anchor="middle" opacity="0.65">one cell</text>
<text x="523" y="285.5" font-size="13" text-anchor="middle" opacity="0.65">a neighbouring cell</text>
</g>
</svg>
<figcaption>A node, an edge and a face on one cell.</figcaption>
</figure>

The growth file gives a cell a pressure : $$p = -K \ln(V/V_0)$$

pushing its faces outward while its volume $V$ is below the target $V_0$ ( the file caps it with `max_inner_pressure` ), a surface tension pulling the surface tight, & a small damping on every node. The code has an area term too and a bending term, which resists folds between neighbouring faces. Both are switched off in this file, though bending is on for the other tissues. For contact, this file's model has a spring that pushes a node off a neighbouring cell's face when it comes within a cutoff. Where two cells' surfaces face each other closely a node is also coupled to a node of the other cell : the pair is moved to its midpoint & from then on shares force and momentum.

Growth is one line, `target_volume_ += time_step * growth_rate_`. Bigger target volume means more pressure, so the cell swells. Past a division volume it's cut by a plane through its centre, across its longest axis, & each open cut is closed with a Delaunay triangulation of points scattered over it.

A cell that drops under a minimum volume is deleted [ approximating the model's rule for cell death ]. Those deaths aren't logged, so I counted them from cell ids. In `v2.1.0`'s long runs they came to 35 or 36% of all the cells ever born.

One iteration of `v2.1.0` is, in order : divide ( checked every fifth iteration ), refine every mesh by splitting long edges & merging short ones, remove any cell whose refinement failed, contact, internal forces, move the nodes, then last remove the cells that died or diverged. Most of those are loops over the list of cells, which is what OpenMP parallelises. Contact is the expensive one by far, about 3/4th of the timed phases at 100k cells.

<figure>
<svg viewBox="0 0 720 314" role="img" aria-labelledby="fig-iteration-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-iteration-t">One iteration of v2.1.0 on eight threads</title>
<g style="color:var(--global-accent, currentColor)">
<g stroke="currentColor" stroke-width="1" fill="currentColor" fill-opacity="0.08">
<rect x="78" y="92" width="23.2" height="9" rx="1.5"></rect>
<rect x="78" y="106" width="23.2" height="9" rx="1.5"></rect>
<rect x="78" y="120" width="23.2" height="9" rx="1.5"></rect>
<rect x="78" y="134" width="23.2" height="9" rx="1.5"></rect>
<rect x="78" y="148" width="23.2" height="9" rx="1.5"></rect>
<rect x="78" y="162" width="23.2" height="9" rx="1.5"></rect>
<rect x="78" y="176" width="23.2" height="9" rx="1.5"></rect>
<rect x="78" y="190" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="92" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="106" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="120" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="134" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="148" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="162" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="176" width="23.2" height="9" rx="1.5"></rect>
<rect x="104.2" y="190" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="92" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="106" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="120" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="134" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="148" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="162" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="176" width="23.2" height="9" rx="1.5"></rect>
<rect x="130.3" y="190" width="23.2" height="9" rx="1.5"></rect>
<rect x="156.5" y="92" width="23.2" height="9" rx="1.5"></rect>
<rect x="182.7" y="92" width="444.8" height="9" rx="1.5"></rect>
<rect x="182.7" y="106" width="444.8" height="9" rx="1.5"></rect>
<rect x="182.7" y="120" width="444.8" height="9" rx="1.5"></rect>
<rect x="182.7" y="134" width="444.8" height="9" rx="1.5"></rect>
<rect x="182.7" y="148" width="444.8" height="9" rx="1.5"></rect>
<rect x="182.7" y="162" width="444.8" height="9" rx="1.5"></rect>
<rect x="182.7" y="176" width="444.8" height="9" rx="1.5"></rect>
<rect x="182.7" y="190" width="444.8" height="9" rx="1.5"></rect>
<rect x="630.5" y="92" width="23.2" height="9" rx="1.5"></rect>
<rect x="630.5" y="106" width="23.2" height="9" rx="1.5"></rect>
<rect x="630.5" y="120" width="23.2" height="9" rx="1.5"></rect>
<rect x="630.5" y="134" width="23.2" height="9" rx="1.5"></rect>
<rect x="630.5" y="148" width="23.2" height="9" rx="1.5"></rect>
<rect x="630.5" y="162" width="23.2" height="9" rx="1.5"></rect>
<rect x="630.5" y="176" width="23.2" height="9" rx="1.5"></rect>
<rect x="630.5" y="190" width="23.2" height="9" rx="1.5"></rect>
<rect x="656.7" y="92" width="23.2" height="9" rx="1.5"></rect>
<rect x="682.8" y="92" width="23.2" height="9" rx="1.5"></rect>
</g>
<g fill="currentColor" fill-opacity="0.12" stroke="none">
<rect x="156.5" y="106" width="23.2" height="9"></rect>
<rect x="156.5" y="120" width="23.2" height="9"></rect>
<rect x="156.5" y="134" width="23.2" height="9"></rect>
<rect x="156.5" y="148" width="23.2" height="9"></rect>
<rect x="156.5" y="162" width="23.2" height="9"></rect>
<rect x="156.5" y="176" width="23.2" height="9"></rect>
<rect x="156.5" y="190" width="23.2" height="9"></rect>
<rect x="656.7" y="106" width="23.2" height="9"></rect>
<rect x="656.7" y="120" width="23.2" height="9"></rect>
<rect x="656.7" y="134" width="23.2" height="9"></rect>
<rect x="656.7" y="148" width="23.2" height="9"></rect>
<rect x="656.7" y="162" width="23.2" height="9"></rect>
<rect x="656.7" y="176" width="23.2" height="9"></rect>
<rect x="656.7" y="190" width="23.2" height="9"></rect>
<rect x="682.8" y="106" width="23.2" height="9"></rect>
<rect x="682.8" y="120" width="23.2" height="9"></rect>
<rect x="682.8" y="134" width="23.2" height="9"></rect>
<rect x="682.8" y="148" width="23.2" height="9"></rect>
<rect x="682.8" y="162" width="23.2" height="9"></rect>
<rect x="682.8" y="176" width="23.2" height="9"></rect>
<rect x="682.8" y="190" width="23.2" height="9"></rect>
</g>
<path d="M156.5,108.2 L158.8,106 M156.5,112.8 L163.2,106 M158.8,115 L167.8,106 M163.2,115 L172.2,106 M167.8,115 L176.8,106 M172.2,115 L179.7,107.6 M176.8,115 L179.7,112.1 M156.5,122.2 L158.8,120 M156.5,126.8 L163.2,120 M158.8,129 L167.8,120 M163.2,129 L172.2,120 M167.8,129 L176.8,120 M172.2,129 L179.7,121.6 M176.8,129 L179.7,126.1 M156.5,136.2 L158.8,134 M156.5,140.8 L163.2,134 M158.8,143 L167.8,134 M163.2,143 L172.2,134 M167.8,143 L176.8,134 M172.2,143 L179.7,135.6 M176.8,143 L179.7,140.1 M156.5,150.2 L158.8,148 M156.5,154.8 L163.2,148 M158.8,157 L167.8,148 M163.2,157 L172.2,148 M167.8,157 L176.8,148 M172.2,157 L179.7,149.6 M176.8,157 L179.7,154.1 M156.5,164.2 L158.8,162 M156.5,168.8 L163.2,162 M158.8,171 L167.8,162 M163.2,171 L172.2,162 M167.8,171 L176.8,162 M172.2,171 L179.7,163.6 M176.8,171 L179.7,168.1 M156.5,178.2 L158.8,176 M156.5,182.8 L163.2,176 M158.8,185 L167.8,176 M163.2,185 L172.2,176 M167.8,185 L176.8,176 M172.2,185 L179.7,177.6 M176.8,185 L179.7,182.1 M156.5,192.2 L158.8,190 M156.5,196.8 L163.2,190 M158.8,199 L167.8,190 M163.2,199 L172.2,190 M167.8,199 L176.8,190 M172.2,199 L179.7,191.6 M176.8,199 L179.7,196.1 M656.7,108.2 L658.9,106 M656.7,112.8 L663.4,106 M658.9,115 L667.9,106 M663.4,115 L672.4,106 M667.9,115 L676.9,106 M672.4,115 L679.8,107.6 M676.9,115 L679.8,112.1 M656.7,122.2 L658.9,120 M656.7,126.8 L663.4,120 M658.9,129 L667.9,120 M663.4,129 L672.4,120 M667.9,129 L676.9,120 M672.4,129 L679.8,121.6 M676.9,129 L679.8,126.1 M656.7,136.2 L658.9,134 M656.7,140.8 L663.4,134 M658.9,143 L667.9,134 M663.4,143 L672.4,134 M667.9,143 L676.9,134 M672.4,143 L679.8,135.6 M676.9,143 L679.8,140.1 M656.7,150.2 L658.9,148 M656.7,154.8 L663.4,148 M658.9,157 L667.9,148 M663.4,157 L672.4,148 M667.9,157 L676.9,148 M672.4,157 L679.8,149.6 M676.9,157 L679.8,154.1 M656.7,164.2 L658.9,162 M656.7,168.8 L663.4,162 M658.9,171 L667.9,162 M663.4,171 L672.4,162 M667.9,171 L676.9,162 M672.4,171 L679.8,163.6 M676.9,171 L679.8,168.1 M656.7,178.2 L658.9,176 M656.7,182.8 L663.4,176 M658.9,185 L667.9,176 M663.4,185 L672.4,176 M667.9,185 L676.9,176 M672.4,185 L679.8,177.6 M676.9,185 L679.8,182.1 M656.7,192.2 L658.9,190 M656.7,196.8 L663.4,190 M658.9,199 L667.9,190 M663.4,199 L672.4,190 M667.9,199 L676.9,190 M672.4,199 L679.8,191.6 M676.9,199 L679.8,196.1 M682.8,108.2 L685.1,106 M682.8,112.8 L689.6,106 M685.1,115 L694.1,106 M689.6,115 L698.6,106 M694.1,115 L703.1,106 M698.6,115 L706,107.6 M703.1,115 L706,112.1 M682.8,122.2 L685.1,120 M682.8,126.8 L689.6,120 M685.1,129 L694.1,120 M689.6,129 L698.6,120 M694.1,129 L703.1,120 M698.6,129 L706,121.6 M703.1,129 L706,126.1 M682.8,136.2 L685.1,134 M682.8,140.8 L689.6,134 M685.1,143 L694.1,134 M689.6,143 L698.6,134 M694.1,143 L703.1,134 M698.6,143 L706,135.6 M703.1,143 L706,140.1 M682.8,150.2 L685.1,148 M682.8,154.8 L689.6,148 M685.1,157 L694.1,148 M689.6,157 L698.6,148 M694.1,157 L703.1,148 M698.6,157 L706,149.6 M703.1,157 L706,154.1 M682.8,164.2 L685.1,162 M682.8,168.8 L689.6,162 M685.1,171 L694.1,162 M689.6,171 L698.6,162 M694.1,171 L703.1,162 M698.6,171 L706,163.6 M703.1,171 L706,168.1 M682.8,178.2 L685.1,176 M682.8,182.8 L689.6,176 M685.1,185 L694.1,176 M689.6,185 L698.6,176 M694.1,185 L703.1,176 M698.6,185 L706,177.6 M703.1,185 L706,182.1 M682.8,192.2 L685.1,190 M682.8,196.8 L689.6,190 M685.1,199 L694.1,190 M689.6,199 L698.6,190 M694.1,199 L703.1,190 M698.6,199 L706,191.6 M703.1,199 L706,196.1" stroke="currentColor" stroke-width="1.1" fill="none" stroke-linecap="round"></path>
</g>
<path d="M89.6,88 L89.6,21.5 L95.6,21.5 M115.8,88 L115.8,41.5 L121.8,41.5 M141.9,88 L141.9,61.5 L147.9,61.5 M642.1,203 L642.1,218.5 L636.1,218.5 M668.2,203 L668.2,238.5 L662.2,238.5 M694.4,203 L694.4,258.5 L688.4,258.5 M168.1,203 L168.1,218.5 L174.1,218.5 M156.5,86 L156.5,82 L627.5,82 L627.5,86 M72,92 L68,92 L68,199 L72,199" stroke="currentColor" stroke-width="0.75" fill="none" opacity="0.55" stroke-linecap="round" stroke-linejoin="round"></path>
<path d="M78,281 L700.5,281" stroke="currentColor" stroke-width="0.75" fill="none" opacity="0.55"></path>
<path d="M706,281 L700,283.6 L700,278.4 z" fill="currentColor" stroke="none" opacity="0.55"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="62" y="159" font-size="13" text-anchor="end" opacity="0.65">8 threads</text>
<text x="99.6" y="26" font-size="15">divide</text>
<text x="125.8" y="46" font-size="15">reset face types</text>
<text x="151.9" y="66" font-size="15">refine meshes</text>
<text x="632.1" y="223" font-size="15" text-anchor="end">internal forces</text>
<text x="658.2" y="243" font-size="15" text-anchor="end">time integration<tspan dx="8" font-size="13" fill-opacity="0.65">one thread</tspan></text>
<text x="684.4" y="263" font-size="15" text-anchor="end">remove cells<tspan dx="8" font-size="13" fill-opacity="0.65">one thread</tspan></text>
<text x="432" y="46" font-size="15" text-anchor="middle">contact</text>
<text x="432" y="65" font-size="13" text-anchor="middle" opacity="0.65">about three quarters of an iteration at 100,000 cells</text>
<text x="178.1" y="223" font-size="15">grid build<tspan dx="8" font-size="13" fill-opacity="0.65">one thread</tspan></text>
<text x="78" y="301" font-size="13" opacity="0.65">only the share of contact is measured; the other widths are not to scale</text>
<text x="706" y="301" font-size="13" text-anchor="end" opacity="0.65">time</text>
<text x="178.1" y="243" font-size="13" opacity="0.65">hatched: the other seven threads wait</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="62" y="141" font-size="14.5" text-anchor="end" font-weight="600">v2.1.0</text>
</g>
</g>
</svg>
<figcaption>One iteration of v2.1.0 on 8 threads</figcaption>
</figure>

## how far does each version go

I struggled to get `v1.0` to run cleanly, since the sims kept crashing abruptly. This was for the version 1.0 compiled with the switches the growth file's header asked for : contact model 1, polarization off. [ The tag's defaults are contact model 2 & polarization on. ] With that build the growth file ran for eight seconds at its shipped time step, got to 128 cells & stopped on this line from the mesh refiner :

```
The refinement of the mesh of cell 254 failed. The simulation is unstable. 
Reducing the time step might help
```

So I reduced the timestep. Half the step peaked at 163 cells, a quarter at 128, an eighth at 170, every one ending in the same place in the code. With 16 threads it was 128 at every step. The paper grows 125k cells with this code, so I may well be missing something about the setup .

Two fixes I already had in my fork got it moving forward through. The first one re-syncs each cell's local id ( its index in the cell list ) after a cell is deleted. Without it the contact code could end up indexing the wrong cell. The same patch moves the push of new daughter cells out of the parallel division loop. The second is in the refiner : when it split an edge it oriented the new faces from normals cached on the old ones, which could be stale. Now the new faces take the winding of the face they replace. I'd found that one by scanning snapshots from earlier runs of mine. In one of them ~2k of 73k cells had patches of mesh that were inside out.

With both ported back v1.0 ran for hours at `2.5e-8 s`. Six long runs of that patched build, three in each round, all ended on the the same refinement error. With 8 threads they stopped at `22k`, `25k` & `42k` cells, with 16 at `38k`, `74k` & `93k` [ the last of those after 41.7 hours ].

I gave `v2.1.0` seven long runs on the same file + time step. It reached the 150k-cell target in three of them : twice with 16 threads, in 42.1 and 42.5 hours, and once with eight threads in the repeat round, in 43.2. That's at least 1.6 times as far as patched v1.0's best run, in roughly the time that run took to reach `93k`. Its three November runs [ 8 threads ] were still growing at between `142k` and `149k` cells when the 48-hour limit ended them. The seventh, a 16-thread run, hung at `129k` cells. The 8-thread run that got there had a short output path & November's three had long ones, more on that below.

No two repeats of any version are identical : the points that close a division cut come from a clock-seeded generator, & threaded runs aren't bit-reproducible. `v2.1.0`'s repeats still come within a few percent of each other in hours when the thread count and the path length match. Patched `v1.0`'s stopping size spreads far more, 22k to 93k cells.

To get there I had to figure out how stop letting ONE bad cell end a live run. Several of the fixes came out of earlier long runs on a growth setup of mine that has bending switched on, not on the lab's file. The first development build after v2.0 started removing a cell whose mesh has blown up ( a node at NaN, say ) & carrying on. The fourth added a guard on the bending force and a divider that copes with more than one cut loop, among other things. The bending force divides by a triangle's area & had only been protected from an area of exactly zero. Before the guard, an earlier run of mine started throwing nodes far outside the tissue at about 13k cells.

## how fast is it ?

Patched `v1.0` took 23.4 and 24.2 hours to reach 60k cells with 16 threads & `v2.1.0`  took 12.4 both times, so patched v1.0 took 1.92 times as long. At 1k cells it took 1.65 times as long, & from 5k to 30k cells twice as long.

<figure>
<svg viewBox="0 0 720 408" role="img" aria-labelledby="fig-speed-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-speed-t">Hours to reach the same cell count, patched v1.0 and v2.1.0</title>
<g stroke="currentColor" stroke-width="0.75" opacity="0.4" fill="none">
<path d="M196,346 L632,346"></path>
<path d="M266.8,346 L266.8,350"></path>
<path d="M402.1,346 L402.1,350"></path>
<path d="M537.4,346 L537.4,350"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="24">time to reach</text>
<text x="266.8" y="367" text-anchor="middle">6 minutes</text>
<text x="402.1" y="367" text-anchor="middle">1 hour</text>
<text x="537.4" y="367" text-anchor="middle">10 hours</text>
<text x="16" y="392">Log time axis: bars of equal length are equal ratios. 16 threads, 2.5e-8 s, two runs of each build.</text>
<text x="208" y="299.5">patched v1.0 stopped at 74,000 and 93,000 cells</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14" fill="currentColor" stroke="none">
<text x="16" y="68.5">1,000 cells</text>
<text x="16" y="110.5">5,000 cells</text>
<text x="16" y="152.5">10,000 cells</text>
<text x="16" y="194.5">30,000 cells</text>
<text x="16" y="236.5">60,000 cells</text>
<text x="16" y="278.5">100,000 cells</text>
<text x="16" y="320.5">150,000 cells</text>
</g>
<path d="M232.1,64 L261.5,64" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="261.3" cy="64" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="261.6" cy="64" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="231.3" cy="64" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="232.8" cy="64" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="221.3" y="68.5">3 min</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="271.6" y="68.5">5 min</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="246.8" y="53" font-weight="600">1.6 times</text>
</g>
<path d="M353.6,106 L393.7,106" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="393.1" cy="106" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="394.3" cy="106" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="353.8" cy="106" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="353.4" cy="106" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="343.4" y="110.5">26 min</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="404.3" y="110.5">52 min</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="373.6" y="95" font-weight="600">2.0 times</text>
</g>
<path d="M407.5,148 L448.7,148" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="448.1" cy="148" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="449.2" cy="148" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="407.7" cy="148" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="407.3" cy="148" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="397.3" y="152.5">1.1 h</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="459.2" y="152.5">2.2 h</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="428.1" y="137" font-weight="600">2.0 times</text>
</g>
<path d="M493.3,190 L532.8,190" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="532" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="533.6" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="493.8" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="492.8" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="482.8" y="194.5">4.7 h</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="543.6" y="194.5">9.2 h</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="513.1" y="179" font-weight="600">2.0 times</text>
</g>
<path d="M550.1,232 L588.3,232" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="587.3" cy="232" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="589.3" cy="232" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="550.2" cy="232" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="550" cy="232" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="540" y="236.5">12½ h</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="599.3" y="236.5">24 h</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="569.2" y="221" font-weight="600">1.9 times</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="588.8" cy="274" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="590.3" cy="274" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="578.8" y="278.5">24 h</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="622.4" cy="316" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="622" cy="316" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="612" y="320.5">42 h</text>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="176.3" y="68.5" font-weight="600">v2.1.0</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="316.6" y="68.5" font-weight="600">patched v1.0</text>
</g>
</svg>
<figcaption>Hours to each cell count on the growth run, 16 threads, 2.5e-8 s, two runs of each build</figcaption>
</figure>

Over all sims -  `v2.1.0` was **1.89 times as fast** [ 95% interval from 1.85 to 1.92 ]. With 8 threads in November, 10k cells took patched `v1.0` two and a half hours & `v2.1.0` an hour and a quarter. Both builds take nearly the same number of iterations to reach a given size : every run of either build at this time step crossed 10k cells somewhere between iteration 10,110 and 10,220. So the gap is in what one iteration takes, which on patched `v1.0` was between **1.79 and 2.34** times as long.

GNU `time` reports CPU time, so a thread spinning at a barrier counts as busy. By that measure patched v1.0 kept 47% of the 8 cores busy on a three-hour growth run at 2.5e-8 s with 8 threads, `v2.1.0` kept 78% on the matching run. In the repeat it was 40% vs 77% of the 16 hardware threads, so `v2.1.0` kept 1.67 and then 1.93 times as much of the machine busy.

<figure>
<svg viewBox="0 0 720 298" role="img" aria-labelledby="fig-busy-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-busy-t">How much of the machine each build keeps busy</title>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="24">share of the machine kept busy</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="16" y="58" text-anchor="start" font-size="14.5"><tspan>8 threads</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">share of 8 cores</tspan></text>
</g>
<g>
<g fill="currentColor" stroke="none" fill-opacity="0.82">
<path d="M148,70 L178,70 L178,100 L148,100 z"></path>
<path d="M182,70 L212,70 L212,100 L182,100 z"></path>
<path d="M216,70 L246,70 L246,100 L216,100 z"></path>
<path d="M250,70 L272.1,70 L272.1,100 L250,100 z"></path>
</g>
<g fill="none" stroke="currentColor" stroke-width="1" opacity="0.6">
<path d="M148,70 L178,70 L178,100 L148,100 z"></path>
<path d="M182,70 L212,70 L212,100 L182,100 z"></path>
<path d="M216,70 L246,70 L246,100 L216,100 z"></path>
<path d="M250,70 L280,70 L280,100 L250,100 z"></path>
<path d="M284,70 L314,70 L314,100 L284,100 z"></path>
<path d="M318,70 L348,70 L348,100 L318,100 z"></path>
<path d="M352,70 L382,70 L382,100 L352,100 z"></path>
<path d="M386,70 L416,70 L416,100 L386,100 z"></path>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<g fill="currentColor" stroke="none" fill-opacity="0.82">
<path d="M148,107 L178,107 L178,137 L148,137 z"></path>
<path d="M182,107 L212,107 L212,137 L182,137 z"></path>
<path d="M216,107 L246,107 L246,137 L216,137 z"></path>
<path d="M250,107 L280,107 L280,137 L250,137 z"></path>
<path d="M284,107 L314,107 L314,137 L284,137 z"></path>
<path d="M318,107 L348,107 L348,137 L318,137 z"></path>
<path d="M352,107 L359.4,107 L359.4,137 L352,137 z"></path>
</g>
<g fill="none" stroke="currentColor" stroke-width="1" opacity="0.6">
<path d="M148,107 L178,107 L178,137 L148,137 z"></path>
<path d="M182,107 L212,107 L212,137 L182,137 z"></path>
<path d="M216,107 L246,107 L246,137 L216,137 z"></path>
<path d="M250,107 L280,107 L280,137 L250,137 z"></path>
<path d="M284,107 L314,107 L314,137 L284,137 z"></path>
<path d="M318,107 L348,107 L348,137 L318,137 z"></path>
<path d="M352,107 L382,107 L382,137 L352,137 z"></path>
<path d="M386,107 L416,107 L416,137 L386,137 z"></path>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="136" y="90" text-anchor="end" font-weight="600">patched v1.0</text>
<text x="428" y="90">47%</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="136" y="127" text-anchor="end" font-weight="600">v2.1.0</text>
<text x="428" y="127">78%</text>
</g>
</g>
<path d="M472,85 L478,85 L478,122 L472,122" stroke="currentColor" stroke-width="0.9" opacity="0.6" fill="none" stroke-linejoin="round" stroke-linecap="round"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="15" fill="currentColor" stroke="none">
<text x="488" y="108.5" font-weight="600">1.7 times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="16" y="176" text-anchor="start" font-size="14.5"><tspan>16 threads on the same 8 cores</tspan><tspan dx="8" font-size="13" fill-opacity="0.65">share of 16 hardware threads</tspan></text>
</g>
<g>
<g fill="currentColor" stroke="none" fill-opacity="0.82">
<path d="M148,188 L162,188 L162,218 L148,218 z"></path>
<path d="M164,188 L178,188 L178,218 L164,218 z"></path>
<path d="M182,188 L196,188 L196,218 L182,218 z"></path>
<path d="M198,188 L212,188 L212,218 L198,218 z"></path>
<path d="M216,188 L230,188 L230,218 L216,218 z"></path>
<path d="M232,188 L246,188 L246,218 L232,218 z"></path>
<path d="M250,188 L255.8,188 L255.8,218 L250,218 z"></path>
</g>
<g fill="none" stroke="currentColor" stroke-width="1" opacity="0.6">
<path d="M148,188 L162,188 L162,218 L148,218 z"></path>
<path d="M164,188 L178,188 L178,218 L164,218 z"></path>
<path d="M182,188 L196,188 L196,218 L182,218 z"></path>
<path d="M198,188 L212,188 L212,218 L198,218 z"></path>
<path d="M216,188 L230,188 L230,218 L216,218 z"></path>
<path d="M232,188 L246,188 L246,218 L232,218 z"></path>
<path d="M250,188 L264,188 L264,218 L250,218 z"></path>
<path d="M266,188 L280,188 L280,218 L266,218 z"></path>
<path d="M284,188 L298,188 L298,218 L284,218 z"></path>
<path d="M300,188 L314,188 L314,218 L300,218 z"></path>
<path d="M318,188 L332,188 L332,218 L318,218 z"></path>
<path d="M334,188 L348,188 L348,218 L334,218 z"></path>
<path d="M352,188 L366,188 L366,218 L352,218 z"></path>
<path d="M368,188 L382,188 L382,218 L368,218 z"></path>
<path d="M386,188 L400,188 L400,218 L386,218 z"></path>
<path d="M402,188 L416,188 L416,218 L402,218 z"></path>
</g>
</g>
<g style="color:var(--global-accent, currentColor)">
<g fill="currentColor" stroke="none" fill-opacity="0.82">
<path d="M148,225 L162,225 L162,255 L148,255 z"></path>
<path d="M164,225 L178,225 L178,255 L164,255 z"></path>
<path d="M182,225 L196,225 L196,255 L182,255 z"></path>
<path d="M198,225 L212,225 L212,255 L198,255 z"></path>
<path d="M216,225 L230,225 L230,255 L216,255 z"></path>
<path d="M232,225 L246,225 L246,255 L232,255 z"></path>
<path d="M250,225 L264,225 L264,255 L250,255 z"></path>
<path d="M266,225 L280,225 L280,255 L266,255 z"></path>
<path d="M284,225 L298,225 L298,255 L284,255 z"></path>
<path d="M300,225 L314,225 L314,255 L300,255 z"></path>
<path d="M318,225 L332,225 L332,255 L318,255 z"></path>
<path d="M334,225 L348,225 L348,255 L334,255 z"></path>
<path d="M352,225 L356.9,225 L356.9,255 L352,255 z"></path>
</g>
<g fill="none" stroke="currentColor" stroke-width="1" opacity="0.6">
<path d="M148,225 L162,225 L162,255 L148,255 z"></path>
<path d="M164,225 L178,225 L178,255 L164,255 z"></path>
<path d="M182,225 L196,225 L196,255 L182,255 z"></path>
<path d="M198,225 L212,225 L212,255 L198,255 z"></path>
<path d="M216,225 L230,225 L230,255 L216,255 z"></path>
<path d="M232,225 L246,225 L246,255 L232,255 z"></path>
<path d="M250,225 L264,225 L264,255 L250,255 z"></path>
<path d="M266,225 L280,225 L280,255 L266,255 z"></path>
<path d="M284,225 L298,225 L298,255 L284,255 z"></path>
<path d="M300,225 L314,225 L314,255 L300,255 z"></path>
<path d="M318,225 L332,225 L332,255 L318,255 z"></path>
<path d="M334,225 L348,225 L348,255 L334,255 z"></path>
<path d="M352,225 L366,225 L366,255 L352,255 z"></path>
<path d="M368,225 L382,225 L382,255 L368,255 z"></path>
<path d="M386,225 L400,225 L400,255 L386,255 z"></path>
<path d="M402,225 L416,225 L416,255 L402,255 z"></path>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="136" y="208" text-anchor="end" font-weight="600">patched v1.0</text>
<text x="428" y="208">40%</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="136" y="245" text-anchor="end" font-weight="600">v2.1.0</text>
<text x="428" y="245">77%</text>
</g>
</g>
<path d="M472,203 L478,203 L478,240 L472,240" stroke="currentColor" stroke-width="0.9" opacity="0.6" fill="none" stroke-linejoin="round" stroke-linecap="round"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="15" fill="currentColor" stroke="none">
<text x="488" y="226.5" font-weight="600">1.9 times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="12.5" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="286">growth run, three hours each, share of the machine kept busy as reported by GNU time</text>
</g>
</svg>
<figcaption>Share of the machine kept busy on four three-hour growth runs, as GNU time reports it.</figcaption>
</figure>

This is the pragma on the contact loop in each version :

```cpp
#pragma omp parallel for                      // v1.0
#pragma omp parallel for schedule(runtime)    // v2.1.0
```

Every loop over cells that `v1.0` runs in parallel looks like the first line. With no schedule, GCC hands each thread one contiguous block of the cell list & at the end of the loop every thread waits for the slowest block. Contact is where the blocks are of unequal work. Every face is sorted into a grid of small cubes ( *voxels* ) and a node tests only the faces in its own voxel, so a cell costs as much as there are other cells' faces around it. `v1.0` also rebuilds that grid on one thread every iteration, with one heap allocation for each face it inserts into a voxel's linked list.

<figure>
<svg viewBox="0 0 720 422" role="img" aria-labelledby="fig-threads-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-threads-t">Static blocks and dynamic scheduling</title>
<g stroke="currentColor" stroke-width="1">
<rect x="84" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="103" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="122" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="141" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="160" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="179" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="198" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="217" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="236" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="255" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="274" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="293" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="312" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="331" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="350" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="369" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="388" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="407" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="426" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="445" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="464" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="483" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="502" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="521" y="30" width="15" height="15" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
</g>
<g>
<g stroke="currentColor" stroke-width="1">
<rect x="84.8" y="122" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="116.6" y="122" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="164.5" y="122" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="196.4" y="122" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="228.3" y="122" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="276.1" y="122" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="84.8" y="145" width="94.2" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="180.4" y="145" width="110.1" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="292.1" y="145" width="78.2" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="371.8" y="145" width="126.1" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="499.4" y="145" width="94.2" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="595.1" y="145" width="110.1" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="84.8" y="168" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="132.6" y="168" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="164.5" y="168" width="62.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="228.3" y="168" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="276.1" y="168" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="308" y="168" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="84.8" y="191" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="116.6" y="191" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="164.5" y="191" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="196.4" y="191" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="228.3" y="191" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="276.1" y="191" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
</g>
<g fill="currentColor" fill-opacity="0.12" stroke="none">
<rect x="308.8" y="122" width="396.2" height="16"></rect>
<rect x="356.6" y="168" width="348.4" height="16"></rect>
<rect x="308.8" y="191" width="396.2" height="16"></rect>
</g>
<path d="M308.8,125 L311.8,122 M308.8,131 L317.8,122 M308.8,137 L323.8,122 M313.8,138 L329.8,122 M319.8,138 L335.8,122 M325.8,138 L341.8,122 M331.8,138 L347.8,122 M337.8,138 L353.8,122 M343.8,138 L359.8,122 M349.8,138 L365.8,122 M355.8,138 L371.8,122 M361.8,138 L377.8,122 M367.8,138 L383.8,122 M373.8,138 L389.8,122 M379.8,138 L395.8,122 M385.8,138 L401.8,122 M391.8,138 L407.8,122 M397.8,138 L413.8,122 M403.8,138 L419.8,122 M409.8,138 L425.8,122 M415.8,138 L431.8,122 M421.8,138 L437.8,122 M427.8,138 L443.8,122 M433.8,138 L449.8,122 M439.8,138 L455.8,122 M445.8,138 L461.8,122 M451.8,138 L467.8,122 M457.8,138 L473.8,122 M463.8,138 L479.8,122 M469.8,138 L485.8,122 M475.8,138 L491.8,122 M481.8,138 L497.8,122 M487.8,138 L503.8,122 M493.8,138 L509.8,122 M499.8,138 L515.8,122 M505.8,138 L521.8,122 M511.8,138 L527.8,122 M517.8,138 L533.8,122 M523.8,138 L539.8,122 M529.8,138 L545.8,122 M535.8,138 L551.8,122 M541.8,138 L557.8,122 M547.8,138 L563.8,122 M553.8,138 L569.8,122 M559.8,138 L575.8,122 M565.8,138 L581.8,122 M571.8,138 L587.8,122 M577.8,138 L593.8,122 M583.8,138 L599.8,122 M589.8,138 L605.8,122 M595.8,138 L611.8,122 M601.8,138 L617.8,122 M607.8,138 L623.8,122 M613.8,138 L629.8,122 M619.8,138 L635.8,122 M625.8,138 L641.8,122 M631.8,138 L647.8,122 M637.8,138 L653.8,122 M643.8,138 L659.8,122 M649.8,138 L665.8,122 M655.8,138 L671.8,122 M661.8,138 L677.8,122 M667.8,138 L683.8,122 M673.8,138 L689.8,122 M679.8,138 L695.8,122 M685.8,138 L701.8,122 M691.8,138 L705,124.8 M697.8,138 L705,130.8 M703.8,138 L705,136.8 M356.6,171 L359.6,168 M356.6,177 L365.6,168 M356.6,183 L371.6,168 M361.6,184 L377.6,168 M367.6,184 L383.6,168 M373.6,184 L389.6,168 M379.6,184 L395.6,168 M385.6,184 L401.6,168 M391.6,184 L407.6,168 M397.6,184 L413.6,168 M403.6,184 L419.6,168 M409.6,184 L425.6,168 M415.6,184 L431.6,168 M421.6,184 L437.6,168 M427.6,184 L443.6,168 M433.6,184 L449.6,168 M439.6,184 L455.6,168 M445.6,184 L461.6,168 M451.6,184 L467.6,168 M457.6,184 L473.6,168 M463.6,184 L479.6,168 M469.6,184 L485.6,168 M475.6,184 L491.6,168 M481.6,184 L497.6,168 M487.6,184 L503.6,168 M493.6,184 L509.6,168 M499.6,184 L515.6,168 M505.6,184 L521.6,168 M511.6,184 L527.6,168 M517.6,184 L533.6,168 M523.6,184 L539.6,168 M529.6,184 L545.6,168 M535.6,184 L551.6,168 M541.6,184 L557.6,168 M547.6,184 L563.6,168 M553.6,184 L569.6,168 M559.6,184 L575.6,168 M565.6,184 L581.6,168 M571.6,184 L587.6,168 M577.6,184 L593.6,168 M583.6,184 L599.6,168 M589.6,184 L605.6,168 M595.6,184 L611.6,168 M601.6,184 L617.6,168 M607.6,184 L623.6,168 M613.6,184 L629.6,168 M619.6,184 L635.6,168 M625.6,184 L641.6,168 M631.6,184 L647.6,168 M637.6,184 L653.6,168 M643.6,184 L659.6,168 M649.6,184 L665.6,168 M655.6,184 L671.6,168 M661.6,184 L677.6,168 M667.6,184 L683.6,168 M673.6,184 L689.6,168 M679.6,184 L695.6,168 M685.6,184 L701.6,168 M691.6,184 L705,170.6 M697.6,184 L705,176.6 M703.6,184 L705,182.6 M308.8,194 L311.8,191 M308.8,200 L317.8,191 M308.8,206 L323.8,191 M313.8,207 L329.8,191 M319.8,207 L335.8,191 M325.8,207 L341.8,191 M331.8,207 L347.8,191 M337.8,207 L353.8,191 M343.8,207 L359.8,191 M349.8,207 L365.8,191 M355.8,207 L371.8,191 M361.8,207 L377.8,191 M367.8,207 L383.8,191 M373.8,207 L389.8,191 M379.8,207 L395.8,191 M385.8,207 L401.8,191 M391.8,207 L407.8,191 M397.8,207 L413.8,191 M403.8,207 L419.8,191 M409.8,207 L425.8,191 M415.8,207 L431.8,191 M421.8,207 L437.8,191 M427.8,207 L443.8,191 M433.8,207 L449.8,191 M439.8,207 L455.8,191 M445.8,207 L461.8,191 M451.8,207 L467.8,191 M457.8,207 L473.8,191 M463.8,207 L479.8,191 M469.8,207 L485.8,191 M475.8,207 L491.8,191 M481.8,207 L497.8,191 M487.8,207 L503.8,191 M493.8,207 L509.8,191 M499.8,207 L515.8,191 M505.8,207 L521.8,191 M511.8,207 L527.8,191 M517.8,207 L533.8,191 M523.8,207 L539.8,191 M529.8,207 L545.8,191 M535.8,207 L551.8,191 M541.8,207 L557.8,191 M547.8,207 L563.8,191 M553.8,207 L569.8,191 M559.8,207 L575.8,191 M565.8,207 L581.8,191 M571.8,207 L587.8,191 M577.8,207 L593.8,191 M583.8,207 L599.8,191 M589.8,207 L605.8,191 M595.8,207 L611.8,191 M601.8,207 L617.8,191 M607.8,207 L623.8,191 M613.8,207 L629.8,191 M619.8,207 L635.8,191 M625.8,207 L641.8,191 M631.8,207 L647.8,191 M637.8,207 L653.8,191 M643.8,207 L659.8,191 M649.8,207 L665.8,191 M655.8,207 L671.8,191 M661.8,207 L677.8,191 M667.8,207 L683.8,191 M673.8,207 L689.8,191 M679.8,207 L695.8,191 M685.8,207 L701.8,191 M691.8,207 L705,193.8 M697.8,207 L705,199.8 M703.8,207 L705,205.8" stroke="currentColor" stroke-width="1.1" fill="none" stroke-linecap="round"></path>
<path d="M706.5,117 L706.5,212" stroke-width="1.2" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round"></path>
</g>
<g style="color:var(--global-accent, currentColor)">
<g stroke="currentColor" stroke-width="1">
<rect x="84.8" y="277" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="116.6" y="277" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="164.5" y="277" width="126.1" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="292.1" y="277" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="324" y="277" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="355.9" y="277" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="387.8" y="277" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="84.8" y="300" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="132.6" y="300" width="110.1" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="244.2" y="300" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="292.1" y="300" width="62.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="355.9" y="300" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="84.8" y="323" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="116.6" y="323" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="148.5" y="323" width="78.2" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="228.3" y="323" width="110.1" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="339.9" y="323" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="387.8" y="323" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="84.8" y="346" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="116.6" y="346" width="94.2" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="212.3" y="346" width="94.2" height="16" rx="2" fill="currentColor" fill-opacity="0.3"></rect>
<rect x="308" y="346" width="46.3" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="355.9" y="346" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
<rect x="387.8" y="346" width="30.4" height="16" rx="2" fill="currentColor" fill-opacity="0.06"></rect>
</g>
<g fill="currentColor" fill-opacity="0.12" stroke="none">
<rect x="420.4" y="277" width="13.4" height="16"></rect>
<rect x="404.5" y="300" width="29.4" height="16"></rect>
<rect x="420.4" y="346" width="13.4" height="16"></rect>
</g>
<path d="M420.4,280 L423.4,277 M420.4,286 L429.4,277 M420.4,292 L433.9,278.6 M425.4,293 L433.9,284.6 M431.4,293 L433.9,290.6 M404.5,303 L407.5,300 M404.5,309 L413.5,300 M404.5,315 L419.5,300 M409.5,316 L425.5,300 M415.5,316 L431.5,300 M421.5,316 L433.9,303.6 M427.5,316 L433.9,309.6 M433.5,316 L433.9,315.6 M420.4,349 L423.4,346 M420.4,355 L429.4,346 M420.4,361 L433.9,347.6 M425.4,362 L433.9,353.6 M431.4,362 L433.9,359.6" stroke="currentColor" stroke-width="1.1" fill="none" stroke-linecap="round"></path>
<path d="M435.4,272 L435.4,367" stroke-width="1.2" stroke="currentColor" fill="none" stroke-linecap="round" stroke-linejoin="round"></path>
</g>
<path d="M197,49 L197,53 L309,53 L309,49 M706.5,233 L706.5,367" stroke="currentColor" stroke-width="0.75" fill="none" opacity="0.5" stroke-linecap="round" stroke-linejoin="round"></path>
<path d="M84,396 L700.5,396" stroke="currentColor" stroke-width="0.75" fill="none" opacity="0.55"></path>
<path d="M706,396 L700,398.6 L700,393.4 z" fill="currentColor" stroke="none" opacity="0.55"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="72" y="42" font-size="13" text-anchor="end" opacity="0.65">the loop</text>
<text x="546" y="42" font-size="13" opacity="0.65">cells in index order</text>
<text x="253" y="70" font-size="13" text-anchor="middle" opacity="0.65">expensive cells</text>
<text x="14" y="106" font-size="15"><tspan font-weight="600">static</tspan><tspan dx="10" font-size="14">v1.0's default: one contiguous block of cells per thread</tspan></text>
<text x="72" y="134.5" font-size="13" text-anchor="end" opacity="0.65">thread 1</text>
<text x="72" y="157.5" font-size="13" text-anchor="end" opacity="0.65">thread 2</text>
<text x="72" y="180.5" font-size="13" text-anchor="end" opacity="0.65">thread 3</text>
<text x="72" y="203.5" font-size="13" text-anchor="end" opacity="0.65">thread 4</text>
<text x="72" y="289.5" font-size="13" text-anchor="end" opacity="0.65">thread 1</text>
<text x="72" y="312.5" font-size="13" text-anchor="end" opacity="0.65">thread 2</text>
<text x="72" y="335.5" font-size="13" text-anchor="end" opacity="0.65">thread 3</text>
<text x="72" y="358.5" font-size="13" text-anchor="end" opacity="0.65">thread 4</text>
<text x="699" y="228" font-size="13" text-anchor="end" opacity="0.65">loop ends</text>
<text x="442.9" y="383" font-size="13" opacity="0.65">loop ends</text>
<text x="706" y="415" font-size="13" text-anchor="end" opacity="0.65">time</text>
<text x="703" y="106" font-size="13" text-anchor="end" opacity="0.65">hatched: waiting</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="14" y="261" font-size="15"><tspan font-weight="600" fill-opacity="0">dynamic</tspan><tspan dx="10" font-size="14" font-weight="600" fill-opacity="0">v2.1.0's contact loop:</tspan><tspan dx="5" font-size="14">a free thread takes the next cell</tspan></text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="14" y="261" font-size="15"><tspan font-weight="600">dynamic</tspan><tspan dx="10" font-size="14" font-weight="600">v2.1.0's contact loop:</tspan><tspan dx="5" font-size="14" fill-opacity="0">a free thread takes the next cell</tspan></text>
</g>
</g>
</svg>
<figcaption>The same loop over cells under a static and a dynamic schedule, drawn with four threads.</figcaption>
</figure>

In my fork the hot loops take their schedule at run time. By default the contact loop runs under `dynamic` : a thread takes one cell at a time & comes back for the next. The force loops run `guided`, the refiner loop is still static. I named that default mode `adaptive`. There's also a phase detector + a cost estimate in there that's meant to change the schedule as the tissue grows, if needed.

The runtime schedules went into `v2.0` together with a `std::vector` in place of each voxel's linked list, along with other changes. Time integration & the grid build still run on one thread in `v2.1`. The earliest build of mine that gets far enough on this tissue to time is the first development build after `v2.0`. To 60k cells it was already as fast as `v2.1.0` : 12.5 hours in both of its 16-thread runs, next to 12.4.

The small tissues gained more than the growth run did, with 16 threads at least. A vesicle of 432 cells around a fluid-filled lumen, run for 100k iterations, took patched `v1.0` 15.6 hours and `v2.1.0` 5.4, both averaged over the runs that finished. That makes `v2.1.0` 2.9 times as fast. The tube, 192 cells, went from 5.6 hours to 2.6. The two layered vesicles are over in minutes : 27 down to 8 for the one with a single layer of cells, 25 down to 8 for the one with several. The smallest gain on these tissues is the tube in November with 8 threads, where patched `v1.0` took 1.7 times as long. These tissues use a different contact model from the growth run, a face-based variant of the same node coupling, whose contact search I sped up seperately in one of the development builds.

<figure>
<svg viewBox="0 0 720 307" role="img" aria-labelledby="fig-small-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-small-t">Time to finish a small tissue, patched v1.0 and v2.1.0</title>
<g stroke="currentColor" stroke-width="0.75" opacity="0.4" fill="none">
<path d="M196,228 L632,228"></path>
<path d="M266.8,228 L266.8,232"></path>
<path d="M402.1,228 L402.1,232"></path>
<path d="M537.4,228 L537.4,232"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="24">time to finish</text>
<text x="266.8" y="249" text-anchor="middle">6 minutes</text>
<text x="402.1" y="249" text-anchor="middle">1 hour</text>
<text x="537.4" y="249" text-anchor="middle">10 hours</text>
<text x="16" y="274">Log time axis: bars of equal length are equal ratios. 16 threads.</text>
<text x="16" y="291">Vesicle of 432 cells: every finished run at three settings, 9 and 8 runs. The others: one run of each build.</text>
<text x="16" y="212">100,000 iterations</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14" fill="currentColor" stroke="none">
<text x="16" y="68.5">multilayer vesicle</text>
<text x="16" y="110.5">monolayer vesicle</text>
<text x="16" y="152.5">tube of 192 cells</text>
<text x="16" y="194.5">vesicle of 432 cells</text>
</g>
<path d="M285.7,64 L351.7,64" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="351.7" cy="64" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="285.7" cy="64" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="275.7" y="68.5">8 min</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="361.7" y="68.5">25 min</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="318.7" y="53" font-weight="600">3.1 times</text>
</g>
<path d="M284,106 L355.8,106" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="355.8" cy="106" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="284" cy="106" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="274" y="110.5">8 min</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="365.8" y="110.5">27 min</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="319.9" y="95" font-weight="600">3.4 times</text>
</g>
<path d="M458.4,148 L503.6,148" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="503.6" cy="148" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="458.4" cy="148" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="448.4" y="152.5">2.6 h</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="513.6" y="152.5">5.6 h</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="481" y="137" font-weight="600">2.2 times</text>
</g>
<path d="M500.8,190 L563.4,190" stroke="currentColor" stroke-width="3" opacity="0.35" fill="none"></path>
<g>
<circle cx="563.6" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="563.4" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="564.3" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="560.9" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="561.7" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="561.5" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="566.3" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="565" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="498.9" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="498.4" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="499.8" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="502.5" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="500.3" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="499.2" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="502.8" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="502.4" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<circle cx="502.5" cy="190" r="4.2" fill="currentColor" stroke="none"></circle>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="488.4" y="194.5">5½ h</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="576.3" y="194.5">15½ h</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="532.1" y="179" font-weight="600">2.9 times</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="end" fill="currentColor" stroke="none">
<text x="228.3" y="68.5" font-weight="600">v2.1.0</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="417.1" y="68.5" font-weight="600">patched v1.0</text>
</g>
</svg>
<figcaption>Four small tissues, 16 threads.</figcaption>
</figure>

## the output path

One 16-thread run of `v2.1.0` reached 125k cells in 27.7 hours when two others took 32.6h and 32.7h, far outside the usual spread between repeats. It was the same binary & the same input [ the fast one is the run that later hung ]. The three differed in their output directories, & in machine and zone as well. So I ran ten more on a single machine and changed nothing but the path. On the growth run the contact phase goes at one of two speeds, and the length of a run's output path decides which : 27 characters or fewer & it's fast, 28 or more & it's slow. On a 16-thread run to 125k cells that one character is worth about five hours. Two of the ten paths were a single character apart, one on each side. Launch order and the size of the enviroment made no difference. The longest path I've tried is 38 characters.

I see the same split in 31 growth runs with 8 threads, `v2.1.0`'s and the development builds' together. The 15 with long paths had a median contact search 18% longer than the 16 with short ones.

<figure>
<svg viewBox="0 0 720 312" role="img" aria-labelledby="fig-path-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-path-t">Contact search time by the length of the output path</title>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="24">contact search, milliseconds per 1,000 cells,</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="41">by the number of characters in the output path</text>
</g>
<g stroke="currentColor" stroke-width="0.75" opacity="0.4" fill="none">
<path d="M112,252 L648,252"></path>
<path d="M165.6,252 L165.6,256"></path>
<path d="M219.2,252 L219.2,256"></path>
<path d="M272.8,252 L272.8,256"></path>
<path d="M326.4,252 L326.4,256"></path>
<path d="M380,252 L380,256"></path>
<path d="M433.6,252 L433.6,256"></path>
<path d="M487.2,252 L487.2,256"></path>
<path d="M540.8,252 L540.8,256"></path>
<path d="M594.4,252 L594.4,256"></path>
<path d="M100,199.2 L104,199.2"></path>
<path d="M100,146.4 L104,146.4"></path>
<path d="M100,93.7 L104,93.7"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="96" y="256.5" text-anchor="end">0</text>
<text x="96" y="203.7" text-anchor="end">50</text>
<text x="96" y="150.9" text-anchor="end">100</text>
<text x="96" y="98.2" text-anchor="end">150 ms</text>
<text x="165.6" y="273" text-anchor="middle">24</text>
<text x="219.2" y="273" text-anchor="middle">25</text>
<text x="272.8" y="273" text-anchor="middle">26</text>
<text x="326.4" y="273" text-anchor="middle">27</text>
<text x="380" y="273" text-anchor="middle">28</text>
<text x="433.6" y="273" text-anchor="middle">29</text>
<text x="487.2" y="273" text-anchor="middle">30</text>
<text x="540.8" y="273" text-anchor="middle">31</text>
<text x="594.4" y="273" text-anchor="middle">32</text>
</g>
<g opacity="0.45">
<circle cx="165.6" cy="107.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="173.1" cy="106.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="158.1" cy="105.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="143.1" cy="102.6" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="195.6" cy="102.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="135.6" cy="101.5" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="203.1" cy="100.7" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="169.3" cy="99.7" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="128.1" cy="99.3" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="210.6" cy="99.3" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="161.8" cy="97.8" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="176.8" cy="97.8" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="441.1" cy="77.7" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="426.1" cy="77.3" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="448.6" cy="75.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="418.6" cy="72.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="540.8" cy="79.8" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="548.3" cy="77.5" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="533.3" cy="76.4" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="555.8" cy="76.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="525.8" cy="75.2" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="563.3" cy="73.7" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="518.3" cy="73.4" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="570.8" cy="73.4" r="3.4" fill="currentColor" stroke="none"></circle>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="180.6" cy="104.6" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="150.6" cy="104.4" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="188.1" cy="104.4" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="219.2" cy="104.5" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="433.6" cy="78" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="594.4" cy="77.6" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="601.9" cy="74" r="3.4" fill="currentColor" stroke="none"></circle>
</g>
<g stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round">
<path d="M110.2,102.4 L229.6,102.4"></path>
<path d="M408.2,76.2 L612.3,76.2"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="17" text-anchor="middle" fill="currentColor" stroke="none">
<text x="353.2" y="92.3" font-weight="600">1.2 times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="353.2" y="110.3" text-anchor="middle">as long at the median</text>
</g>
<g stroke="currentColor" stroke-width="1" opacity="0.45" fill="none" stroke-dasharray="1 4.5" stroke-linecap="round">
<path d="M353.2,62 L353.2,69.3"></path>
<path d="M353.2,122.3 L353.2,252"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="362.2" y="240">the switch, from a separate test of ten runs</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14" fill="currentColor" stroke="none">
<text x="169.9" y="130.4" text-anchor="middle">16 runs</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="169.9" y="147.4" text-anchor="middle">24 or 25 characters</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14" fill="currentColor" stroke="none">
<text x="510.2" y="104.2" text-anchor="middle">15 runs</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="510.2" y="121.2" text-anchor="middle">29 to 32 characters</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="594.4" y="59.2" font-weight="600">v2.1.0</text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="487.2" y="59.2" text-anchor="middle">development builds</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="12.5" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="300">growth run, 8 threads, 31 runs, each read at about 8,500 cells</text>
</g>
</svg>
<figcaption>Time in the contact search by the length of the output path, 31 growth runs with 8 threads. No run lands between the two groups.</figcaption>
</figure>

With 16 threads the long-path runs spend 25% longer in contact, and a whole run to 125k cells takes 18% longer. Wherever I compare times on the growth run, both runs are on the same side of that line.

If you run it yourself, keep the path short. That goes for the growth run only, on the vesicle the shorter path was the slower one ( though the day and the machine had changed there too ). I haven't measured how a path length gets into a contact search, and memory alignment is only my guess.

## how much memory

The two patched `v1.0` runs used 13.5 and 14.1 GiB of resident memory at 60k cells with 16 threads, the two `v2.1.0` runs 8.0 each. So patched `v1.0` used 72% more. The ratio is 1.40 at 10k cells & 1.81 at 90k, where the one patched run still going had 21.5 GiB and `v2.1.0` had 11.9. `v2.1.0` adds 0.13 GiB per thousand cells all the way up & finished the two 16-thread runs at 19.4 GiB.

<figure>
<svg viewBox="0 0 720 388" role="img" aria-labelledby="fig-memory-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-memory-t">Resident memory by cell count, patched v1.0 and v2.1.0</title>
<g stroke="currentColor" stroke-width="0.75" opacity="0.4" fill="none">
<path d="M60,338 L640,338"></path>
<path d="M98.2,338 L98.2,342"></path>
<path d="M288.9,338 L288.9,342"></path>
<path d="M403.4,338 L403.4,342"></path>
<path d="M632.4,338 L632.4,342"></path>
<path d="M48,209.2 L52,209.2"></path>
<path d="M48,88.3 L52,88.3"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="24">resident memory</text>
<text x="44" y="213.7" text-anchor="end">10 GiB</text>
<text x="44" y="92.8" text-anchor="end">20 GiB</text>
<text x="98.2" y="359" text-anchor="middle">10,000</text>
<text x="288.9" y="359" text-anchor="middle">60,000</text>
<text x="403.4" y="359" text-anchor="middle">90,000</text>
<text x="632.4" y="359" text-anchor="middle">150,000 cells</text>
</g>
<g stroke="currentColor" stroke-width="1.5" fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="M61.8,328.1 L80.7,317.3 L93.2,309.8 L101.3,302.8 L112,295.9 L122,289.2 L134.5,283 L147.2,275.1 L152.5,269.6 L164.4,263.3 L170.9,257 L182.1,250.6 L187.3,245.7 L198.8,238.2 L202.3,235 L210.9,227.1 L221.2,221 L223.6,218.1 L237.1,210 L244.7,204 L248.2,200.7 L252.7,194.7 L264.9,186.7 L273.9,181 L275.8,177.9 L277.3,172.1 L291.7,164.3 L301.5,158.7 L305.3,155.8 L304.7,152.7 L309.3,145 L327.5,137.3 L332.8,132.1 L337.4,127.2 L337.8,124.8 L339.7,119.9 L348.5,111.5 L365,104.4 L371.5,99.8 L374.9,96.8 L373.8,94.5 L373.9,89.8 L388.6,82.3 L398.5,74.4 L405.6,68.6 L411.7,64.6 L414.8,62.8" fill="none"></path>
<path d="M62.3,327.8 L75.9,320.1 L86.4,313.7 L93.9,308.9 L102,303.4 L110.9,297.5 L119.7,291.8 L122.6,288.6 L134,282.6 L136.6,277.9 L147.7,272.6 L149.6,269.5 L160.4,262.5 L165.1,259.8 L172,254.1 L179.9,248.9 L183.3,246.9 L188.6,241.8 L197.1,236.1 L203.6,233 L202.8,230.7 L212.7,223.5 L221.1,218.2 L225.5,214.8 L225.6,212.6 L232.3,207 L244.3,201.2 L247.2,197.2 L250.7,194.8 L250.6,192.6 L253.7,186.9 L267.3,181 L273.3,175.1 L278.7,172.3 L279.4,170.1 L279,168.1 L286.2,161.8 L293,156.2 L300.3,151.7 L308.6,148.6 L310.1,146.2 L309.2,144.4 L308.8,140.7 L320.2,135.1 L328.7,129.1 L335.7,123.9 L340.9,120.5 L342.9,116.5 L343.7,114.7 L343.2,112.9 L344.5,112.3" fill="none"></path>
</g>
<g>
<path d="M410.8,58.8 L418.8,66.8 M410.8,66.8 L418.8,58.8" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
<path d="M340.5,108.3 L348.5,116.3 M340.5,116.3 L348.5,108.3" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"></path>
</g>
<g style="color:var(--global-accent, currentColor)" stroke="currentColor" stroke-width="2" fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="M62.6,328.1 L92,315.5 L111.5,306.4 L133.2,298.8 L148.5,291.9 L164.8,285.4 L183.9,281.1 L202.3,271.2 L211.9,266.2 L229.5,259.2 L242.9,254.4 L256.6,248.7 L269.5,243.6 L285.2,235.9 L291.1,232.1 L311.3,226.2 L321,221.9 L327.6,218.5 L348.4,211.9 L357.4,207.8 L361,201.9 L379.5,196.6 L394.2,191.5 L399.7,188.5 L405.6,185.8 L423.6,180.5 L437,175.6 L444.1,172.2 L447.5,169.9 L462.9,162.3 L478.1,156.7 L487.9,153.1 L492.6,150.6 L497.4,148.5 L512.4,143.8 L527,138.8 L537.8,134.6 L543.8,131.8 L547.3,129.3 L555.6,126.4 L571.7,121.3 L585,112.5 L595.3,108.9 L600.5,106 L604.4,104.4 L609.3,102.1 L623.3,98.2 L631.1,95.7 L634.6,95.4" fill="none"></path>
<path d="M62.6,328.1 L91.8,315.4 L112.6,306.6 L133.1,298.3 L148.5,292.2 L165.5,284.8 L183.4,277.7 L203.1,270.9 L216.8,265.4 L229,258.9 L246.6,253.1 L255.8,248.2 L272.9,242.8 L285.8,235.3 L293,231.8 L313.4,225.6 L319.3,222 L331.5,217.6 L349.8,211.5 L355.6,208 L362.3,202.4 L383.3,196.1 L394,191.8 L396.8,189.5 L408.3,185.5 L426.7,179.9 L436.8,175.8 L440.5,173.2 L447.6,167.2 L465.6,161.6 L479.4,156.8 L486.2,153.8 L489.5,151.7 L499.4,148.8 L516.4,143.3 L529.2,138.5 L536.8,135.2 L540.1,132.9 L545.8,130.3 L560.7,125.2 L574.4,116.8 L586.7,112.3 L593.5,109.1 L597.7,107.3 L600.7,105.5 L613,101.9 L628.5,96.8 L631.8,95.8 L634.3,95.4" fill="none"></path>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="634.6" cy="95.4" r="3.4" fill="currentColor" stroke="none"></circle>
<circle cx="634.3" cy="95.4" r="3.4" fill="currentColor" stroke="none"></circle>
</g>
<path d="M98.2,315.8 L98.2,338" stroke="currentColor" stroke-width="0.75" opacity="0.3" stroke-dasharray="2 4" fill="none"></path>
<path d="M98.2,306 L98.2,312.8" stroke="currentColor" stroke-width="1.6" fill="none"></path>
<path d="M98.2,302 L98.2,280" stroke="currentColor" stroke-width="0.75" opacity="0.5" fill="none"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" text-anchor="middle" fill="currentColor" stroke="none">
<text x="102.2" y="274" font-weight="600">1.4 times</text>
</g>
<path d="M288.9,236 L288.9,338" stroke="currentColor" stroke-width="0.75" opacity="0.3" stroke-dasharray="2 4" fill="none"></path>
<g stroke="currentColor" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-linejoin="round">
<path d="M288.9,166.1 L288.9,229"></path>
<path d="M285.4,171.6 L288.9,166.1 L292.4,171.6"></path>
<path d="M285.4,223.5 L288.9,229 L292.4,223.5"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="297.9" y="191.2" font-weight="600">1.7 times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="273.9" y="158.1" text-anchor="end">14 GiB</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="296.9" y="250">8 GiB</text>
</g>
</g>
<path d="M403.4,189.6 L403.4,338" stroke="currentColor" stroke-width="0.75" opacity="0.3" stroke-dasharray="2 4" fill="none"></path>
<g stroke="currentColor" stroke-width="1.1" fill="none" stroke-linecap="round" stroke-linejoin="round">
<path d="M403.4,73.8 L403.4,182.6"></path>
<path d="M399.9,79.3 L403.4,73.8 L406.9,79.3"></path>
<path d="M399.9,177.1 L403.4,182.6 L406.9,177.1"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="412.4" y="134.8" font-weight="600">1.8 times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="426.8" y="63.8" font-weight="600">patched v1.0</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="426.8" y="81.8">22 GiB at 93,000 cells,</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="426.8" y="98.8">where the run stopped</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="640" y="194.7" text-anchor="end" font-size="14.5"><tspan font-weight="600">v2.1.0</tspan></text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="640" y="212.7" text-anchor="end">19 GiB at 150,000 cells</text>
</g>
</svg>
<figcaption>Resident memory as the tissue grows. The two patched v1.0 lines are the runs of it that got furthest, to 74k and 93k cells.</figcaption>
</figure>

When a division fails after the two daughters have been built, the daughters are never freed. My first three development builds grew by 0.64 to 0.69 GiB per thousand cells, five times what `v2.1.0` does.

## how runs end

A case is one tissue at one setting, & we setup all variants for each build :

- the growth run at four time steps
- the vesicle at five values of its parameter epsilon, from 1 to 4
- four layered-tissue files, which are a monolayer vesicle, a multilayer one, a longer-running vesicle file and a longer-running monolayer file
- the tube
- six small check files of one or two cells

18 of the 20 use the lab's files, several at time steps or parameter values I chose, & 2 are finer-mesh variants I added. I count a case as finished only if every run of it reached its end ( or its planned time limit ) without a cell removed as unstable.

<figure>
<svg viewBox="0 0 720 520.5" role="img" aria-labelledby="fig-cases-t" style="width:100%;height:auto;max-width:720px;color:inherit" xmlns="http://www.w3.org/2000/svg">
<title id="fig-cases-t">How each of the 20 cases ended on v1.0, patched v1.0 and v2.1.0</title>
<circle cx="22" cy="21.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M100.6,18.1 L107.4,24.9 M100.6,24.9 L107.4,18.1" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" opacity="0.65" fill="currentColor" stroke="none">
<text x="32" y="26">finished</text>
<text x="114" y="26">stopped with an error</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14" text-anchor="middle" fill="currentColor" stroke="none">
<text x="386" y="26">v1.0</text>
<text x="470" y="26">patched v1.0</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="554" y="26" text-anchor="middle" font-size="14"><tspan font-weight="600">v2.1.0</tspan></text>
</g>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="16" y="64.5">growth run</text>
<text x="128" y="64.5" opacity="0.65">time step 1e-7 s, as shipped</text>
<text x="128" y="80" opacity="0.65">5e-8 s</text>
<text x="128" y="95.5" opacity="0.65">2.5e-8 s</text>
<text x="128" y="111" opacity="0.65">1.25e-8 s</text>
<text x="16" y="134.5">vesicle</text>
<text x="128" y="134.5" opacity="0.65">ε 1</text>
<text x="128" y="150" opacity="0.65">ε 1.5</text>
<text x="128" y="165.5" opacity="0.65">ε 2</text>
<text x="128" y="181" opacity="0.65">ε 3</text>
<text x="128" y="196.5" opacity="0.65">ε 4</text>
<text x="16" y="220">vesicle layers</text>
<text x="128" y="220" opacity="0.65">monolayer</text>
<text x="128" y="235.5" opacity="0.65">multilayer</text>
<text x="128" y="251" opacity="0.65">long file</text>
<text x="128" y="266.5" opacity="0.65">monolayer, long file</text>
<text x="16" y="290">tube</text>
<text x="16" y="313.5">analytic checks</text>
<text x="128" y="313.5" opacity="0.65">one cell</text>
<text x="128" y="329" opacity="0.65">one cell, Laplace pressure</text>
<text x="128" y="344.5" opacity="0.65">two cells apart</text>
<text x="128" y="360" opacity="0.65">two cells apart, variant</text>
<text x="128" y="375.5" opacity="0.65">two cells touching</text>
<text x="128" y="391" opacity="0.65">two cells touching, variant</text>
</g>
<g>
<path d="M382.7,56.7 L389.3,63.3 M382.7,63.3 L389.3,56.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,72.2 L389.3,78.8 M382.7,78.8 L389.3,72.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,87.7 L389.3,94.3 M382.7,94.3 L389.3,87.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,103.2 L389.3,109.8 M382.7,109.8 L389.3,103.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,126.7 L389.3,133.3 M382.7,133.3 L389.3,126.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,142.2 L389.3,148.8 M382.7,148.8 L389.3,142.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="386" cy="161" r="4" fill="currentColor" stroke="none"></circle>
<path d="M382.7,173.2 L389.3,179.8 M382.7,179.8 L389.3,173.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,188.7 L389.3,195.3 M382.7,195.3 L389.3,188.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="386" cy="215.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="386" cy="231" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="386" cy="246.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M382.7,258.7 L389.3,265.3 M382.7,265.3 L389.3,258.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="386" cy="285.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M382.7,305.7 L389.3,312.3 M382.7,312.3 L389.3,305.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,321.2 L389.3,327.8 M382.7,327.8 L389.3,321.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,336.7 L389.3,343.3 M382.7,343.3 L389.3,336.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="386" cy="355.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M382.7,367.7 L389.3,374.3 M382.7,374.3 L389.3,367.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M382.7,383.2 L389.3,389.8 M382.7,389.8 L389.3,383.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
</g>
<g>
<path d="M466.7,56.7 L473.3,63.3 M466.7,63.3 L473.3,56.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M466.7,72.2 L473.3,78.8 M466.7,78.8 L473.3,72.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M466.7,87.7 L473.3,94.3 M466.7,94.3 L473.3,87.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="470" cy="106.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M466.7,126.7 L473.3,133.3 M466.7,133.3 L473.3,126.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="470" cy="145.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="470" cy="161" r="4" fill="currentColor" stroke="none"></circle>
<path d="M466.7,173.2 L473.3,179.8 M466.7,179.8 L473.3,173.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M466.7,188.7 L473.3,195.3 M466.7,195.3 L473.3,188.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="470" cy="215.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="470" cy="231" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="470" cy="246.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M466.7,258.7 L473.3,265.3 M466.7,265.3 L473.3,258.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="470" cy="285.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M466.7,305.7 L473.3,312.3 M466.7,312.3 L473.3,305.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M466.7,321.2 L473.3,327.8 M466.7,327.8 L473.3,321.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M466.7,336.7 L473.3,343.3 M466.7,343.3 L473.3,336.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<circle cx="470" cy="355.5" r="4" fill="currentColor" stroke="none"></circle>
<path d="M466.7,367.7 L473.3,374.3 M466.7,374.3 L473.3,367.7" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
<path d="M466.7,383.2 L473.3,389.8 M466.7,389.8 L473.3,383.2" stroke="currentColor" stroke-width="1.4" fill="none" stroke-linecap="round"></path>
</g>
<g style="color:var(--global-accent, currentColor)">
<circle cx="554" cy="60" r="3.8" fill="none" stroke="currentColor" stroke-width="1.5"></circle>
<circle cx="554" cy="75.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="91" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="106.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="130" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="145.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="161" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="176.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="192" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="215.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="231" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="246.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="262" r="3.8" fill="none" stroke="currentColor" stroke-width="1.5"></circle>
<path d="M548.6,267.4 L559.4,256.6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" fill="none"></path>
<circle cx="554" cy="285.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="309" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="324.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="340" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="355.5" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="371" r="4" fill="currentColor" stroke="none"></circle>
<circle cx="554" cy="386.5" r="3.8" fill="none" stroke="currentColor" stroke-width="1.5"></circle>
<path d="M548.6,391.9 L559.4,381.1" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" fill="none"></path>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13" fill="currentColor" stroke="none">
<text x="568" y="64.5">cells removed</text>
<text x="568" y="266.5">tissue lost</text>
<text x="568" y="391">tissue lost</text>
</g>
</g>
<path d="M16,401.5 L704,401.5" stroke="currentColor" stroke-width="0.75" opacity="0.35" fill="none"></path>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="13.5" fill="currentColor" stroke="none">
<text x="16" y="424.5">cases finished, of 20</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="16" text-anchor="middle" font-weight="600" fill="currentColor" stroke="none">
<text x="386" y="424.5">6</text>
<text x="470" y="424.5">8</text>
</g>
<g style="color:var(--global-accent, currentColor)">
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" fill="currentColor" stroke="none">
<text x="554" y="424.5" text-anchor="middle" font-size="16"><tspan font-weight="600">17</tspan></text>
</g>
</g>
<g stroke="currentColor" stroke-width="0.9" opacity="0.6" fill="none" stroke-linejoin="round" stroke-linecap="round">
<path d="M470,431.5 L470,440.5 L550,440.5 L550,431.5"></path>
<path d="M386,431.5 L386,462.5 L554,462.5 L554,431.5"></path>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="14.5" fill="currentColor" stroke="none">
<text x="568" y="441.5" font-weight="600">2.1 times</text>
<text x="568" y="465.5" font-weight="600">2.8 times</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="12.5" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="492.5">November benchmark, 8 threads. Finished means every run of the case reached its end,</text>
</g>
<g font-family="-apple-system, system-ui, sans-serif" aria-hidden="true" font-size="12.5" opacity="0.65" fill="currentColor" stroke="none">
<text x="16" y="508.5">or its planned time limit, with no cell removed as unstable.</text>
</g>
</svg>
<figcaption>The 20 cases with 8 threads in November and how the runs of each one ended on the three builds.</figcaption>
</figure>

Tagged `v1.0` finished 6 of the 20 with 8 threads, patched `v1.0` finished 8 & `v2.1.0` finished 17, more than twice as many as either. In the repeat it was 7, 8 and 15. In both rounds `v2.1.0` finished every case that either `v1.0` build did.

When a mesh went wrong in `v1.0` the run stopped with an error, nearly always the refiner's. 48 of patched `v1.0's` 83 runs ended like that & 30 of tagged `v1.0's` 43. `v2.1.0` had no error exit in 88 runs, and one hang. But 17 of those 88 weren't usable [ 7 of 44 in November, 10 of 44 in the repeat ] : the hang, and 16 runs that got to the end after removing cells, in four of them half the tissue or more.

With 8 threads it missed three cases :

- the growth run at the shipped time step, 1e-7 s, where it reaches 150,000 cells but removes cells all the way there. In November that run took 21.7 hours and removed 93,310 of them
- the longer-running monolayer file, where it removed 400 of 434 cells and still exited with status 0
- a two-cell contact file, one of my finer-mesh variants, that ended with one cell

Both `v1.0` builds stopped on all three. With 16 threads `v2.1.0` missed two more : the run that hung, & a three-hour run at half the shipped step which removed 4 cells where the November one had removed none.

That one hang was the fast 16-thread run with the short path, which froze after 29.6 hours. The two repeats of the same binary went straight past the size where it froze.

I fixed 22 bugs between `v1.0` and `v2.1.0` that I'd traced to a cause. Some turned up in long runs, the rest under the sanitizers or in code review. One of the fixes repairs a regression of mine : my first multi-loop divider produced daughters the refiner couldn't repair, and v2.1.0 refuses those divisions. A 20-hour silent stall at ~16k cells came down to a single diverged node overflowing the contact grid's voxel count. Another run died at ~80k cells because one cell's failed refinement threw an exception that went all the way up to `main()`, which ended the run.

`v2.1.0` refuses 25% of all division attempts on this file [ 21% while the tissue is under 30k cells, 27% past 125k ]. My first estimatw of <5% on a saved mesh, was far too low. A refusal comes when the cut can't be closed, and its logged for future. The mother cell is kept & tries again at a later check, which is also what `v1.0` does with a mother whose division fails.

## eight threads and sixteen

One iteration of `v2.1.0` or the development builds took 14% less wall time with 16 threads than with 8, over 14 matched pairs of runs between 10k and 60k cells. The refiner took 0.66 of its 8-thread time, the force loops 0.71 & contact 0.91, and time integration took as long as before.

`v2.1.0`'s three November runs took 36.9 to 38.6 hours to pass 125k cells, the matching 16-thread runs 32.6 and 32.7. For that the extra threads used CPU at ~1.9 times the rate & spent 1.6 and 1.7 times the CPU time. Linux counts the 16 hardware threads as 16 CPUs, so part of that is two threads sharing one core. The machine is billed by the hour whatever its cores are doing, so I'd take that. Part of the gain may not be threads at all, those 16-thread runs were a week later than their partners. I did start one pair together on the same day : there the 16-thread run got to 125k cells in 0.8 of the time, 27.7 hours vs 33.8.

## still open

I haven't bounded the Delaunay loop behind the hang yet. Force accumulation in the contact model the growth run uses isn't thread-safe, so two threads can write to one node & a force gets lost. Removal of diverged cells has no limit [ which is what happened on the longer-running monolayer file ], while removal after a failed refinement is at least capped per iteration. The bending force isn't the exact gradient of its energy, and the vesicle, the layers & the tube all use it.

The time per iteration is what I'd most like to bring down : with 16 threads one iteration of `v2.1.0` takes 0.3 seconds at 2k cells and 28 seconds at 100k.

<style>
a.btn-soft {
  display: inline-block;
  margin: 0 0.5rem 0.55rem 0;
  padding: 0.5em 1.05em;
  font-size: 0.92rem;
  font-weight: 500;
  line-height: 1.3;
  color: inherit;
  text-decoration: none;
  border-radius: 8px;
  border: 1px solid rgba(128, 128, 128, 0.30);
  border: 1px solid color-mix(in srgb, currentColor 22%, transparent);
  background: rgba(128, 128, 128, 0.06);
  background: color-mix(in srgb, currentColor 5%, transparent);
  transition: background-color .18s ease, border-color .18s ease, color .18s ease;
}
a.btn-soft:hover {
  text-decoration: none;
  border-color: rgba(128, 128, 128, 0.55);
  border-color: color-mix(in srgb, currentColor 42%, transparent);
  background: rgba(128, 128, 128, 0.12);
  background: color-mix(in srgb, currentColor 11%, transparent);
}
a.btn-soft--primary {
  font-weight: 600;
  border-color: rgba(128, 128, 128, 0.55);
  border-color: color-mix(in srgb, currentColor 42%, transparent);
}
</style>

[Fork on GitHub](https://github.com/nilesh-patil/simucell3d){: .btn-soft .btn-soft--primary} [Project page](/portfolio/simucell3d/){: .btn-soft} [SimuCell3D paper (Nature Computational Science, 2024)](https://www.nature.com/articles/s43588-024-00620-9){: .btn-soft}
