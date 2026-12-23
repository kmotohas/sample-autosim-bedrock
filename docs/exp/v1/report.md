# Wake forecast experiments
Condition means across starts; medians across runs. Lower main vRMSE is better.

|Size|Split|Method|Main vRMSE|Run means|
|---:|---|---|---:|---|
|0|test_id|coarse_lbm_eq|1.311|{'coarse_lbm-eq': 1.3108678771279962}|
|0|test_id|coarse_lbm_neq|1.314|{'coarse_lbm-neq': 1.3136613184969197}|
|0|test_id|persistence|0.731|{'persistence': 0.7309645021052245}|
|0|test_ood_slant|coarse_lbm_eq|1.336|{'coarse_lbm-eq': 1.3363997335685691}|
|0|test_ood_slant|coarse_lbm_neq|1.343|{'coarse_lbm-neq': 1.3426599112396875}|
|0|test_ood_slant|persistence|0.7296|{'persistence': 0.7295989844514585}|
|0|test_ood_speed|coarse_lbm_eq|1.506|{'coarse_lbm-eq': 1.5059786036592753}|
|0|test_ood_speed|coarse_lbm_neq|1.507|{'coarse_lbm-neq': 1.5065103543337912}|
|0|test_ood_speed|persistence|0.8759|{'persistence': 0.8758800899624792}|
|0|val|coarse_lbm_eq|1.318|{'coarse_lbm-eq': 1.3176266723280619}|
|0|val|coarse_lbm_neq|1.318|{'coarse_lbm-neq': 1.3182394063106821}|
|0|val|persistence|0.7319|{'persistence': 0.7318851576392934}|
|16|test_id|analog|0.3827|{'analog-16': 0.3826859326698945}|
|16|test_id|convnext|0.2447|{'nn-convnext-16-lr1e-4-w84-s0': 0.199646083885701, 'nn-convnext-16-s1': 0.4529154602175923, 'nn-convnext-16-s2-r': 0.21952481918437788}|
|16|test_id|fno|0.1086|{'nn-fno-16-lr3e-4-w128-s0': 0.09893446180641326, 'nn-fno-16-s1': 0.10300706703612988, 'nn-fno-16-s2': 0.1750493391942688}|
|16|test_id|hybrid|1.296|{'hybrid-16': 1.296433649070695}|
|16|test_id|pod|0.1866|{'pod-16': 0.18664205998076383}|
|16|test_id|unet|0.8603|{'nn-unet-16-lr3e-4-w32-s0': 20996094.135621972, 'nn-unet-16-s1': 0.8038326808171232, 'nn-unet-16-s2': 1.4868174842311888}|
|16|test_id|unet_multistep|0.1236|{'nn-unet_multistep-16-lr3e-4-w64-s0': 0.12043298813054876, 'nn-unet_multistep-16-s1': 5371093.961544589, 'nn-unet_multistep-16-s2': 0.10902077096643117}|
|16|test_ood_slant|analog|0.5964|{'analog-16': 0.5964065752415494}|
|16|test_ood_slant|convnext|0.3728|{'nn-convnext-16-lr1e-4-w84-s0': 0.32785477752646186, 'nn-convnext-16-s1': 0.6179719005316385, 'nn-convnext-16-s2-r': 15869140.974155316}|
|16|test_ood_slant|fno|0.1477|{'nn-fno-16-lr3e-4-w128-s0': 0.14030116962361905, 'nn-fno-16-s1': 0.13657400840592493, 'nn-fno-16-s2': 0.19551104153180188}|
|16|test_ood_slant|hybrid|1.326|{'hybrid-16': 1.326036369747202}|
|16|test_ood_slant|pod|2.026e+07|{'pod-16': 20263672.15661575}|
|16|test_ood_slant|unet|7.324e+05|{'nn-unet-16-lr3e-4-w32-s0': 14892578.631342791, 'nn-unet-16-s1': 0.9885228515858788, 'nn-unet-16-s2': 29052736.082091022}|
|16|test_ood_slant|unet_multistep|0.1648|{'nn-unet_multistep-16-lr3e-4-w64-s0': 0.15262720697900076, 'nn-unet_multistep-16-s1': 38085937.77202803, 'nn-unet_multistep-16-s2': 0.14863405812925679}|
|16|test_ood_speed|analog|0.6787|{'analog-16': 0.6786845895260155}|
|16|test_ood_speed|convnext|0.4909|{'nn-convnext-16-lr1e-4-w84-s0': 0.30187287381280103, 'nn-convnext-16-s1': 0.536290189052318, 'nn-convnext-16-s2-r': 0.5973355581262996}|
|16|test_ood_speed|fno|0.3083|{'nn-fno-16-lr3e-4-w128-s0': 0.31347019436108126, 'nn-fno-16-s1': 0.288088051679474, 'nn-fno-16-s2': 0.32418795782218324}|
|16|test_ood_speed|hybrid|1.492|{'hybrid-16': 1.4915998981831882}|
|16|test_ood_speed|pod|0.4575|{'pod-16': 0.4575348771909624}|
|16|test_ood_speed|unet|2.441e+05|{'nn-unet-16-lr3e-4-w32-s0': 41503907.29667656, 'nn-unet-16-s1': 1.0958774993340155, 'nn-unet-16-s2': 244142.44639830044}|
|16|test_ood_speed|unet_multistep|0.385|{'nn-unet_multistep-16-lr3e-4-w64-s0': 0.4105244192123578, 'nn-unet_multistep-16-s1': 0.2690829364076155, 'nn-unet_multistep-16-s2': 0.3873946783414706}|
|16|val|analog|0.3796|{'analog-16': 0.3795985164653829}|
|16|val|convnext|0.2229|{'nn-convnext-16-lr1e-4-w84-s0': 0.19959060905858533, 'nn-convnext-16-s1': 0.45470575075429887, 'nn-convnext-16-s2-r': 0.1877224955013992}|
|16|val|fno|0.1008|{'nn-fno-16-lr3e-4-w128-s0': 0.09503150243483655, 'nn-fno-16-s1': 0.09571225948271551, 'nn-fno-16-s2': 0.157017812905122}|
|16|val|hybrid|1.301|{'hybrid-16': 1.3009313068523753}|
|16|val|pod|0.2098|{'pod-16': 0.2097954539963795}|
|16|val|unet|0.7787|{'nn-unet-16-lr3e-4-w32-s0': 0.33173742785160065, 'nn-unet-16-s1': 0.7787435708270098, 'nn-unet-16-s2': 1.4596609243271441}|
|16|val|unet_multistep|0.1062|{'nn-unet_multistep-16-lr3e-4-w64-s0': 0.09904007475362442, 'nn-unet_multistep-16-s1': 0.19969267971785104, 'nn-unet_multistep-16-s2': 0.0960724518659943}|
|38|test_id|analog|0.2702|{'analog-38': 0.2701742341935143}|
|38|test_id|autosim|0.01928|{'e1-fable-38-1-r': 0.019329877757645917, 'e1-fable-38-2-r': 0.018339885981568754, 'e1-fable-38-3-r': 0.021621529956753538}|
|38|test_id|autosim_astra|0.09058|{'e7-codex-astra-38-1': 0.09723845904267489, 'e7-codex-astra-38-2': 0.08507691214467117, 'e7-codex-astra-38-3': 0.09452196862310921}|
|38|test_id|autosim_e6|0.02696|{'e6-fable-38-1-r': 0.02531029028410009, 'e6-fable-38-2-r': 0.015354969797602447, 'e6-fable-38-3-r': 0.06823289878688894}|
|38|test_id|autosim_opus|0.07011|{'e7-claude-opus-38-1': 0.05117925067218458, 'e7-claude-opus-38-2': 0.14627214089623855, 'e7-claude-opus-38-3': 0.06346337199752422}|
|38|test_id|convnext|0.2506|{'nn-convnext-38-lr1e-4-w42-s0': 13061523.66531769, 'nn-convnext-38-s1': 0.4225527692284211, 'nn-convnext-38-s2': 0.20067695586278694}|
|38|test_id|fno|0.04978|{'nn-fno-38-lr1e-4-w128-s0': 0.04870923323179921, 'nn-fno-38-s1': 0.05182423809020197, 'nn-fno-38-s2': 0.05069314513357504}|
|38|test_id|hybrid|1.282|{'hybrid-38': 1.2821771635775683}|
|38|test_id|pod|0.1482|{'pod-38': 0.14818897517189206}|
|38|test_id|unet|3.418e+06|{'nn-unet-38-lr1e-4-w32-s0': 19653320.70464484, 'nn-unet-38-s1': 12573242.499899697, 'nn-unet-38-s2': 148071290.1979736}|
|38|test_id|unet_multistep|0.0898|{'nn-unet_multistep-38-lr3e-4-w64-s0': 0.05498417007255392, 'nn-unet_multistep-38-s1': 0.09400598585444661, 'nn-unet_multistep-38-s2': 0.15180412059748433}|
|38|test_ood_slant|analog|0.4906|{'analog-38': 0.4905884231054085}|
|38|test_ood_slant|autosim|0.0454|{'e1-fable-38-1-r': 0.10234047200211685, 'e1-fable-38-2-r': 0.03777690635732675, 'e1-fable-38-3-r': 0.05015356203848724}|
|38|test_ood_slant|autosim_astra|0.1606|{'e7-codex-astra-38-1': 0.16106044754373033, 'e7-codex-astra-38-2': 0.137730253879817, 'e7-codex-astra-38-3': 0.1800468173990856}|
|38|test_ood_slant|autosim_e6|0.04646|{'e6-fable-38-1-r': 0.03022642871334083, 'e6-fable-38-2-r': 0.056856884723383364, 'e6-fable-38-3-r': 0.0654887243857547}|
|38|test_ood_slant|autosim_opus|0.1958|{'e7-claude-opus-38-1': 0.15835701984354306, 'e7-claude-opus-38-2': 0.21633877435891777, 'e7-claude-opus-38-3': 0.25133962499489604}|
|38|test_ood_slant|convnext|2.295e+07|{'nn-convnext-38-lr1e-4-w42-s0': 103515625.38399476, 'nn-convnext-38-s1': 22949219.274950016, 'nn-convnext-38-s2': 17578125.430977926}|
|38|test_ood_slant|fno|0.1192|{'nn-fno-38-lr1e-4-w128-s0': 0.11625826848486209, 'nn-fno-38-s1': 0.1111798720643434, 'nn-fno-38-s2': 0.1600120065905713}|
|38|test_ood_slant|hybrid|1.311|{'hybrid-38': 1.311284402555697}|
|38|test_ood_slant|pod|0.224|{'pod-38': 0.2240395481565431}|
|38|test_ood_slant|unet|8.74e+07|{'nn-unet-38-lr1e-4-w32-s0': 91796875.43864265, 'nn-unet-38-s1': 8300781.729307275, 'nn-unet-38-s2': 692382812.985732}|
|38|test_ood_slant|unet_multistep|0.1611|{'nn-unet_multistep-38-lr3e-4-w64-s0': 0.12184546746728189, 'nn-unet_multistep-38-s1': 0.15107643613840296, 'nn-unet_multistep-38-s2': 0.2539731676690422}|
|38|test_ood_speed|analog|0.5089|{'analog-38': 0.5089075370488814}|
|38|test_ood_speed|autosim|0.06456|{'e1-fable-38-1-r': 0.06357297180442946, 'e1-fable-38-2-r': 0.058989053699171276, 'e1-fable-38-3-r': 0.07528342025683463}|
|38|test_ood_speed|autosim_astra|0.1356|{'e7-codex-astra-38-1': 0.13631823481915625, 'e7-codex-astra-38-2': 0.1360727153156903, 'e7-codex-astra-38-3': 0.16307304373765247}|
|38|test_ood_speed|autosim_e6|0.05564|{'e6-fable-38-1-r': 0.041848460876479726, 'e6-fable-38-2-r': 0.05174899049898035, 'e6-fable-38-3-r': 0.09977870152860333}|
|38|test_ood_speed|autosim_opus|0.1396|{'e7-claude-opus-38-1': 0.10420160337681537, 'e7-claude-opus-38-2': 0.22667166533921748, 'e7-claude-opus-38-3': 0.13943682750686515}|
|38|test_ood_speed|convnext|0.5103|{'nn-convnext-38-lr1e-4-w42-s0': 0.391615082996339, 'nn-convnext-38-s1': 0.7847952622132155, 'nn-convnext-38-s2': 0.5312496989972485}|
|38|test_ood_speed|fno|0.1552|{'nn-fno-38-lr1e-4-w128-s0': 0.15514670577995246, 'nn-fno-38-s1': 0.13410195614133136, 'nn-fno-38-s2': 0.16378974433425258}|
|38|test_ood_speed|hybrid|1.474|{'hybrid-38': 1.474240733358037}|
|38|test_ood_speed|pod|0.3246|{'pod-38': 0.32462897019706966}|
|38|test_ood_speed|unet|9.619e+07|{'nn-unet-38-lr1e-4-w32-s0': 582519531.6472094, 'nn-unet-38-s1': 0.7866888999913785, 'nn-unet-38-s2': 100585939.28173451}|
|38|test_ood_speed|unet_multistep|0.1787|{'nn-unet_multistep-38-lr3e-4-w64-s0': 0.16303287454929755, 'nn-unet_multistep-38-s1': 0.16535875739338873, 'nn-unet_multistep-38-s2': 0.33216788047573226}|
|38|val|analog|0.3196|{'analog-38': 0.3195980597062764}|
|38|val|autosim|0.02215|{'e1-fable-38-1-r': 0.02187377601418505, 'e1-fable-38-2-r': 0.023477476176577056, 'e1-fable-38-3-r': 0.021921988252331288}|
|38|val|autosim_astra|0.1009|{'e7-codex-astra-38-1': 0.1107681568909904, 'e7-codex-astra-38-2': 0.09377784925705492, 'e7-codex-astra-38-3': 0.11674935211620001}|
|38|val|autosim_e6|0.02906|{'e6-fable-38-1-r': 0.025079498033919477, 'e6-fable-38-2-r': 0.017263082995954433, 'e6-fable-38-3-r': 0.06546856052374925}|
|38|val|autosim_opus|0.0724|{'e7-claude-opus-38-1': 0.060636976539404974, 'e7-claude-opus-38-2': 0.160999445518118, 'e7-claude-opus-38-3': 0.062335149619304434}|
|38|val|convnext|0.2862|{'nn-convnext-38-lr1e-4-w42-s0': 0.27443144810379133, 'nn-convnext-38-s1': 0.447757754382416, 'nn-convnext-38-s2': 0.20002165797385388}|
|38|val|fno|0.05914|{'nn-fno-38-lr1e-4-w128-s0': 0.057802200617938435, 'nn-fno-38-s1': 0.05967227741727327, 'nn-fno-38-s2': 0.06281715136548864}|
|38|val|hybrid|1.287|{'hybrid-38': 1.2865318934951642}|
|38|val|pod|0.1684|{'pod-38': 0.16838291438253733}|
|38|val|unet|2.441e+05|{'nn-unet-38-lr1e-4-w32-s0': 244141.0278479289, 'nn-unet-38-s1': 22705078.425188858, 'nn-unet-38-s2': 123535157.40340102}|
|38|val|unet_multistep|0.1005|{'nn-unet_multistep-38-lr3e-4-w64-s0': 0.0626105902692158, 'nn-unet_multistep-38-s1': 0.09838876248106532, 'nn-unet_multistep-38-s2': 0.16629533222919896}|
|96|test_id|analog|0.203|{'analog-96': 0.20295842470422026}|
|96|test_id|convnext|0.126|{'nn-convnext-96-lr3e-4-w42-s0': 0.20037289794125332, 'nn-convnext-96-s1': 0.08155660595918161, 'nn-convnext-96-s2': 0.1275926605312283}|
|96|test_id|fno|0.04071|{'nn-fno-96-lr3e-4-w64-s0': 0.036259425089375456, 'nn-fno-96-s1': 0.03761494962792884, 'nn-fno-96-s2': 0.15627668741855494}|
|96|test_id|hybrid|1.281|{'hybrid-96': 1.2809519718561977}|
|96|test_id|pod|0.1437|{'pod-96': 0.14365982050374052}|
|96|test_id|unet|6.104e+06|{'nn-unet-96-lr1e-4-w64-s0': 0.19711710564587906, 'nn-unet-96-s1': 212646485.02795663, 'nn-unet-96-s2': 11230469.029478902}|
|96|test_id|unet_multistep|0.08485|{'nn-unet_multistep-96-lr3e-4-w64-s0': 0.08406352830079519, 'nn-unet_multistep-96-s1': 0.05973603322277782, 'nn-unet_multistep-96-s2': 0.14003049912864798}|
|96|test_ood_slant|analog|0.3613|{'analog-96': 0.3613012552566416}|
|96|test_ood_slant|convnext|0.2017|{'nn-convnext-96-lr3e-4-w42-s0': 0.27133898780921334, 'nn-convnext-96-s1': 0.18359247169809784, 'nn-convnext-96-s2': 24902343.91201173}|
|96|test_ood_slant|fno|0.1264|{'nn-fno-96-lr3e-4-w64-s0': 0.12343624664080424, 'nn-fno-96-s1': 0.11454728786476914, 'nn-fno-96-s2': 0.2285206460117405}|
|96|test_ood_slant|hybrid|1.31|{'hybrid-96': 1.3097064612063365}|
|96|test_ood_slant|pod|0.2205|{'pod-96': 0.22047454304137398}|
|96|test_ood_slant|unet|9.619e+07|{'nn-unet-96-lr1e-4-w64-s0': 0.48004602634879334, 'nn-unet-96-s1': 236328125.70759624, 'nn-unet-96-s2': 130371094.08324309}|
|96|test_ood_slant|unet_multistep|0.1405|{'nn-unet_multistep-96-lr3e-4-w64-s0': 0.13965461987831496, 'nn-unet_multistep-96-s1': 0.09825951945900527, 'nn-unet_multistep-96-s2': 0.19450292233554417}|
|96|test_ood_speed|analog|0.4374|{'analog-96': 0.43735278848898407}|
|96|test_ood_speed|convnext|0.2067|{'nn-convnext-96-lr3e-4-w42-s0': 0.34364657610148674, 'nn-convnext-96-s1': 0.1926856019751818, 'nn-convnext-96-s2': 0.1975969121878482}|
|96|test_ood_speed|fno|0.1232|{'nn-fno-96-lr3e-4-w64-s0': 0.10661251419906032, 'nn-fno-96-s1': 0.11210404854601488, 'nn-fno-96-s2': 0.26115496842412156}|
|96|test_ood_speed|hybrid|1.471|{'hybrid-96': 1.4705925126911845}|
|96|test_ood_speed|pod|0.2587|{'pod-96': 0.2586640430479308}|
|96|test_ood_speed|unet|0.6818|{'nn-unet-96-lr1e-4-w64-s0': 0.6296013564644947, 'nn-unet-96-s1': 608642578.7267926, 'nn-unet-96-s2': 0.6487782299691012}|
|96|test_ood_speed|unet_multistep|0.1712|{'nn-unet_multistep-96-lr3e-4-w64-s0': 0.16217345669853495, 'nn-unet_multistep-96-s1': 0.1684938973930266, 'nn-unet_multistep-96-s2': 0.2065666820340311}|
|96|val|analog|0.2614|{'analog-96': 0.2613643911280953}|
|96|val|convnext|0.143|{'nn-convnext-96-lr3e-4-w42-s0': 0.20047453062841375, 'nn-convnext-96-s1': 0.08475310848867554, 'nn-convnext-96-s2': 10498047.012261014}|
|96|val|fno|0.05401|{'nn-fno-96-lr3e-4-w64-s0': 0.048584907364877056, 'nn-fno-96-s1': 0.05144252446811584, 'nn-fno-96-s2': 0.16163392390167253}|
|96|val|hybrid|1.285|{'hybrid-96': 1.2851979695546618}|
|96|val|pod|0.1641|{'pod-96': 0.16413312601085417}|
|96|val|unet|1.953e+06|{'nn-unet-96-lr1e-4-w64-s0': 0.19814927509184696, 'nn-unet-96-s1': 158935547.57713565, 'nn-unet-96-s2': 5126953.435785003}|
|96|val|unet_multistep|0.0824|{'nn-unet_multistep-96-lr3e-4-w64-s0': 0.08111159258358379, 'nn-unet_multistep-96-s1': 0.061959825409546844, 'nn-unet_multistep-96-s2': 0.13839256979005177}|
|192|test_id|analog|0.1641|{'analog-192': 0.1640880993845818}|
|192|test_id|convnext|0.4704|{'nn-convnext-192-lr3e-4-w84-s0': 0.24148569770318862, 'nn-convnext-192-s1': 27709961.30188425, 'nn-convnext-192-s2': 0.6879194766604053}|
|192|test_id|fno|0.03917|{'nn-fno-192-lr3e-4-w64-s0': 0.03459573446487173, 'nn-fno-192-s1': 0.035365869451038076, 'nn-fno-192-s2': 0.15041712748634106}|
|192|test_id|hybrid|2.441e+05|{'hybrid-192': 244141.91226366413}|
|192|test_id|pod|0.1383|{'pod-192': 0.1383021484881291}|
|192|test_id|unet|5.371e+06|{'nn-unet-192-lr1e-4-w64-s0': 32348633.064703666, 'nn-unet-192-s1': 4150391.1664486867, 'nn-unet-192-s2': 29418945.555378664}|
|192|test_id|unet_multistep|0.07419|{'nn-unet_multistep-192-lr1e-4-w64-s0': 0.0677082967621088, 'nn-unet_multistep-192-s1': 0.06272194466097261, 'nn-unet_multistep-192-s2': 0.22663316483447254}|
|192|test_ood_slant|analog|0.31|{'analog-192': 0.3100378953881232}|
|192|test_ood_slant|convnext|0.7456|{'nn-convnext-192-lr3e-4-w84-s0': 0.4593764022574903, 'nn-convnext-192-s1': 133789063.05599058, 'nn-convnext-192-s2': 0.8180676507764861}|
|192|test_ood_slant|fno|0.117|{'nn-fno-192-lr3e-4-w64-s0': 0.11882251864494259, 'nn-fno-192-s1': 0.10225168051947855, 'nn-fno-192-s2': 0.19731022005957732}|
|192|test_ood_slant|hybrid|1.316|{'hybrid-192': 1.3161503468991054}|
|192|test_ood_slant|pod|0.2109|{'pod-192': 0.2109222936555041}|
|192|test_ood_slant|unet|4.907e+07|{'nn-unet-192-lr1e-4-w64-s0': 54687500.48845232, 'nn-unet-192-s1': 38818360.233943865, 'nn-unet-192-s2': 216308593.97963148}|
|192|test_ood_slant|unet_multistep|0.1443|{'nn-unet_multistep-192-lr1e-4-w64-s0': 0.13244775078540208, 'nn-unet_multistep-192-s1': 0.12043055462696972, 'nn-unet_multistep-192-s2': 0.27789937432087625}|
|192|test_ood_speed|analog|0.4267|{'analog-192': 0.4266639742233751}|
|192|test_ood_speed|convnext|0.4568|{'nn-convnext-192-lr3e-4-w84-s0': 0.4202338995388866, 'nn-convnext-192-s1': 0.3515099428243978, 'nn-convnext-192-s2': 0.7174547203126561}|
|192|test_ood_speed|fno|0.1087|{'nn-fno-192-lr3e-4-w64-s0': 0.09034257059581122, 'nn-fno-192-s1': 0.09977121017361497, 'nn-fno-192-s2': 0.24372209778295043}|
|192|test_ood_speed|hybrid|4.883e+05|{'hybrid-192': 488282.72884994134}|
|192|test_ood_speed|pod|0.2468|{'pod-192': 0.24676277325639728}|
|192|test_ood_speed|unet|2.441e+06|{'nn-unet-192-lr1e-4-w64-s0': 16357422.467762923, 'nn-unet-192-s1': 2197266.434629091, 'nn-unet-192-s2': 9277344.39532673}|
|192|test_ood_speed|unet_multistep|0.1882|{'nn-unet_multistep-192-lr1e-4-w64-s0': 0.1777685980647099, 'nn-unet_multistep-192-s1': 0.16990182357899292, 'nn-unet_multistep-192-s2': 0.3215080698548429}|
|192|val|analog|0.1648|{'analog-192': 0.16478736118287052}|
|192|val|convnext|0.488|{'nn-convnext-192-lr3e-4-w84-s0': 0.24656047885393312, 'nn-convnext-192-s1': 23193359.739285573, 'nn-convnext-192-s2': 0.7005043792904677}|
|192|val|fno|0.0509|{'nn-fno-192-lr3e-4-w64-s0': 0.042841659759986925, 'nn-fno-192-s1': 0.04824685295431195, 'nn-fno-192-s2': 0.15833490774260084}|
|192|val|hybrid|1.292|{'hybrid-192': 1.2918104941709792}|
|192|val|pod|0.1574|{'pod-192': 0.15742438504334233}|
|192|val|unet|6.104e+06|{'nn-unet-192-lr1e-4-w64-s0': 16845703.377830084, 'nn-unet-192-s1': 6591797.415036406, 'nn-unet-192-s2': 44677734.60662584}|
|192|val|unet_multistep|0.08039|{'nn-unet_multistep-192-lr1e-4-w64-s0': 0.06792973337632888, 'nn-unet_multistep-192-s1': 0.07356968398956239, 'nn-unet_multistep-192-s2': 0.24334229644671138}|
|384|test_id|analog|0.1388|{'analog-384': 0.13882162067378562}|
|384|test_id|autosim|0.002662|{'e2-fable-384-1-r4': 0.002129308317942177, 'e2-fable-384-2-r4': 0.003674477241372906, 'e2-fable-384-3-r4': 0.002733686784975745}|
|384|test_id|convnext|8.545e+05|{'nn-convnext-384-lr3e-4-w42-s0': 0.23897431064583896, 'nn-convnext-384-s1': 1098633.059870967, 'nn-convnext-384-s2': 19287109.663867787}|
|384|test_id|fno|0.02594|{'nn-fno-384-lr3e-4-w128-s0': 0.02669627579469209, 'nn-fno-384-s1': 0.024186947999524033, 'nn-fno-384-s2': 0.026488819594641503}|
|384|test_id|hybrid|3.662e+05|{'hybrid-384': 366212.2289825671}|
|384|test_id|pod|0.1384|{'pod-384': 0.1383643362107848}|
|384|test_id|unet|7.324e+05|{'nn-unet-384-lr1e-4-w64-s0': 122070.52803322522, 'nn-unet-384-s1': 181884766.60653675, 'nn-unet-384-s2': 610351.7527635323}|
|384|test_id|unet_multistep|0.1299|{'nn-unet_multistep-384-lr1e-4-w32-s0': 0.12180039818835664, 'nn-unet_multistep-384-s1': 0.23958959387661366, 'nn-unet_multistep-384-s2': 0.12016952292006564}|
|384|test_ood_slant|analog|0.2242|{'analog-384': 0.224241066493598}|
|384|test_ood_slant|autosim|0.04631|{'e2-fable-384-1-r4': 0.11697804140450273, 'e2-fable-384-2-r4': 0.05227777335897081, 'e2-fable-384-3-r4': 0.040448786121796754}|
|384|test_ood_slant|convnext|1.221e+06|{'nn-convnext-384-lr3e-4-w42-s0': 0.3588748492013958, 'nn-convnext-384-s1': 4882812.843696442, 'nn-convnext-384-s2': 68359375.36326326}|
|384|test_ood_slant|fno|0.08418|{'nn-fno-384-lr3e-4-w128-s0': 0.08352324682137893, 'nn-fno-384-s1': 0.07249872793820558, 'nn-fno-384-s2': 0.10205910390935675}|
|384|test_ood_slant|hybrid|1.321|{'hybrid-384': 1.3207643405776859}|
|384|test_ood_slant|pod|0.2073|{'pod-384': 0.20734032894371923}|
|384|test_ood_slant|unet|5.029e+07|{'nn-unet-384-lr1e-4-w64-s0': 3417969.145691459, 'nn-unet-384-s1': 392578125.6991155, 'nn-unet-384-s2': 57861328.39489005}|
|384|test_ood_slant|unet_multistep|0.1686|{'nn-unet_multistep-384-lr1e-4-w32-s0': 0.16638031575647744, 'nn-unet_multistep-384-s1': 0.34024014610195485, 'nn-unet_multistep-384-s2': 0.12949391654631176}|
|384|test_ood_speed|analog|0.367|{'analog-384': 0.3670228212393104}|
|384|test_ood_speed|autosim|0.05679|{'e2-fable-384-1-r4': 0.11867916280881041, 'e2-fable-384-2-r4': 0.10396429384829464, 'e2-fable-384-3-r4': 0.01382768015999661}|
|384|test_ood_speed|convnext|0.2877|{'nn-convnext-384-lr3e-4-w42-s0': 0.21012801425208527, 'nn-convnext-384-s1': 0.37667956571160566, 'nn-convnext-384-s2': 0.3207595150700411}|
|384|test_ood_speed|fno|0.07018|{'nn-fno-384-lr3e-4-w128-s0': 0.06788242818868753, 'nn-fno-384-s1': 0.06883917631110903, 'nn-fno-384-s2': 0.07412691592563515}|
|384|test_ood_speed|hybrid|4.883e+05|{'hybrid-384': 488282.7329098359}|
|384|test_ood_speed|pod|0.2452|{'pod-384': 0.24517257187521874}|
|384|test_ood_speed|unet|3.271e+07|{'nn-unet-384-lr1e-4-w64-s0': 1464844.4568564051, 'nn-unet-384-s1': 274169923.0280919, 'nn-unet-384-s2': 31250000.71874169}|
|384|test_ood_speed|unet_multistep|0.3036|{'nn-unet_multistep-384-lr1e-4-w32-s0': 0.3148776482807869, 'nn-unet_multistep-384-s1': 0.3792483492232197, 'nn-unet_multistep-384-s2': 0.21101056156935655}|
|384|val|analog|0.1223|{'analog-384': 0.12231173441391124}|
|384|val|autosim|0.003128|{'e2-fable-384-1-r4': 0.002620767247111533, 'e2-fable-384-2-r4': 0.004736668273677441, 'e2-fable-384-3-r4': 0.0030665525851919307}|
|384|val|convnext|0.2545|{'nn-convnext-384-lr3e-4-w42-s0': 0.24648445296685972, 'nn-convnext-384-s1': 0.23419803460596772, 'nn-convnext-384-s2': 16601562.775501555}|
|384|val|fno|0.03161|{'nn-fno-384-lr3e-4-w128-s0': 0.03298952770131637, 'nn-fno-384-s1': 0.029815522764753296, 'nn-fno-384-s2': 0.03235655154248841}|
|384|val|hybrid|1.296|{'hybrid-384': 1.296212968504951}|
|384|val|pod|0.156|{'pod-384': 0.15600730362508614}|
|384|val|unet|6.592e+06|{'nn-unet-384-lr1e-4-w64-s0': 19531250.20844272, 'nn-unet-384-s1': 149902344.76555395, 'nn-unet-384-s2': 732422.0561311902}|
|384|val|unet_multistep|0.1368|{'nn-unet_multistep-384-lr1e-4-w32-s0': 0.12211434262115367, 'nn-unet_multistep-384-s1': 0.25492727229311896, 'nn-unet_multistep-384-s2': 0.1266115142840722}|

## Hypotheses
- H1: Holm family incomplete
- H2: Holm family incomplete
- H3: Holm family incomplete
- H4: Holm family incomplete

## E5: batch-one 64-step rollout (seconds)
|Method|Device|Instance / processor|Warm median|Warm p95|First call|Setup|Input transfer|Output transfer|
|---|---|---|---:|---:|---:|---:|---:|---:|
|analog|cpu|AWS Fargate ARM64 (8 vCPU) / aarch64 0x41 0xd40|22.9594|23.157|23.192|153.512|0|0|
|autosim|cpu|AWS Fargate ARM64 (8 vCPU) / aarch64 0x41 0xd40|0.167207|0.167685|0.353383|336.625|0|0|
|coarse_lbm|cpu|AWS Fargate ARM64 (8 vCPU) / aarch64 0x41 0xd40|9.73669|9.89122|9.76059|0.544899|0|0|
|convnext|cpu|g4dn.2xlarge / Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz|6.24011|6.4698|6.38976|0.158214|0|0|
|convnext|cuda|g4dn.2xlarge / Tesla T4|1.14597|1.14763|1.38701|0.526839|0.000612411|0.00365119|
|fno|cpu|g4dn.2xlarge / Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz|31.3237|31.5712|31.5514|0.681488|0|0|
|fno|cuda|g4dn.2xlarge / Tesla T4|1.13246|1.13331|1.53388|1.13213|0.000754941|0.00854225|
|hybrid|cpu|AWS Fargate ARM64 (8 vCPU) / aarch64 0x41 0xd40|9.18137|9.25654|9.27296|10799.9|0|0|
|persistence|cpu|AWS Fargate ARM64 (8 vCPU) / aarch64 0x41 0xd40|0.00845648|0.00862159|0.00902563|6.228e-06|0|0|
|pod|cpu|AWS Fargate ARM64 (8 vCPU) / aarch64 0x41 0xd40|0.0330854|0.0331719|0.0332986|390.162|0|0|
|unet|cpu|g4dn.2xlarge / Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz|6.02769|6.13162|6.10585|0.230296|0|0|
|unet|cuda|g4dn.2xlarge / Tesla T4|0.81099|0.813284|1.04766|0.594009|0.000624409|0.00372361|
|unet_multistep|cpu|g4dn.2xlarge / Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz|2.31071|2.37854|2.36986|0.0852648|0|0|
|unet_multistep|cuda|g4dn.2xlarge / Tesla T4|0.301492|0.302277|0.586912|0.429349|0.000618509|0.00367217|
|xlb|cuda|g4dn.2xlarge / Tesla T4|134.688|134.701|142.04|0.892206|0.0255218|0.00713229|
- coarse_lbm_eq (0, test_id): first four saved-step vRMSE vs reference: [0.14678914710152213, 0.1784616472194695, 0.1970462630896234, 0.24427706934866894]
- coarse_lbm_neq (0, test_id): first four saved-step vRMSE vs reference: [0.14520278378632703, 0.17756905094902367, 0.1963559984417069, 0.23878401467909074]
- coarse_lbm_eq (0, test_ood_slant): first four saved-step vRMSE vs reference: [0.14074510564052747, 0.17125906850951275, 0.191279629502476, 0.23821313313962916]
- coarse_lbm_neq (0, test_ood_slant): first four saved-step vRMSE vs reference: [0.13902216176602333, 0.17025130564593075, 0.19045508017130772, 0.23416464010642807]
- coarse_lbm_eq (0, test_ood_speed): first four saved-step vRMSE vs reference: [0.16062840581929, 0.19609214893493773, 0.2242304490453802, 0.3522178461688765]
- coarse_lbm_neq (0, test_ood_speed): first four saved-step vRMSE vs reference: [0.15865591639538723, 0.1948949088251342, 0.22405596924804375, 0.3327866824730191]
- coarse_lbm_eq (0, val): first four saved-step vRMSE vs reference: [0.14467110093424285, 0.18012250109235514, 0.20309722531016736, 0.24904030955452425]
- coarse_lbm_neq (0, val): first four saved-step vRMSE vs reference: [0.14296659746187976, 0.17918319394799118, 0.202443646410194, 0.24454841850226652]

![vrmse_t](vrmse_t.png)

![duration](duration.png)

![k_log10](k_log10.png)

![temporal_change_log10](temporal_change_log10.png)

![data_size](data_size.png)

![ood_degradation](ood_degradation.png)

![accuracy_vs_time](accuracy_vs_time.png)
