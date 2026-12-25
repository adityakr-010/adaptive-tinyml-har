# Reference excerpts from the running notebook; not a standalone executable.


def windows(sids):
    xs=[]; meta=[]
    for sid in sids:
        a=pd.read_csv(records[sid],sep=r'\s+',header=None,dtype=np.float32).to_numpy()
        assert a.shape[1]==54
        t=a[:,0].astype('d'); y=a[:,1].astype(int)
        cuts=np.r_[0,np.flatnonzero((np.diff(y)!=0)|(np.abs(np.diff(t)-.01)>.001))+1,len(a)]
        for seg,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
            if y[lo] not in CLASSES or hi-lo<WIDTH:continue
            v=pd.DataFrame(a[lo:hi,channels]).ffill(limit=100).fillna(0).to_numpy(dtype=np.float32)
            for j in range(0,len(v)-WIDTH+1,HOP):
                xs.append(v[j:j+WIDTH].copy());meta.append([sid,seg,y[lo],t[lo+j]])
    return np.stack(xs),np.array(meta)


def describe(x):
    n=len(x); h=x[:,:,0].mean(1); sites=x[:,:,1:].reshape(n,WIDTH,3,13)
    acc=sites[:,:,:,1:4]; frame=np.stack([acc,sites[:,:,:,7:10],sites[:,:,:,10:13]],axis=3)
    g=acc.mean(1);g=g/(np.linalg.norm(g,axis=-1,keepdims=True)+1e-7)
    length=np.linalg.norm(frame,axis=-1);vert=(frame*g[:,None,:,None,:]).sum(-1)
    wave=np.concatenate([length,vert,np.sqrt(np.maximum(length**2-vert**2,0))],axis=-1)
    c=wave-wave.mean(1,keepdims=True);var=(c*c).mean(1)+1e-7
    stats=[wave.mean(1),np.sqrt(var),abs(np.diff(wave,axis=1)).mean(1)]
    stats += [np.quantile(wave,q,axis=1) for q in (.1,.5,.9)]
    stats += [np.clip((c**3).mean(1)/var**1.5,-8,8)]
    stats += [(c[:,lag:]*c[:,:-lag]).mean(1)/var for lag in (8,20,40,64)]
    power=np.abs(np.fft.rfft(c,axis=1))**2/WIDTH**2
    stats += [power[:,a:b].sum(1) for a,b in [(1,4),(4,8),(8,16),(16,26)]]
    stats += [g,np.abs(g),np.broadcast_to(h[:,None,None],(n,3,1)),sites[:,:,:,0].mean(1)[:,:,None]]
    z=np.concatenate(stats,axis=-1);return (np.sign(z)*np.log1p(abs(z))).astype('f')


def reset_flags(meta):return np.r_[True,(np.diff(meta[:,0])!=0)|(np.diff(meta[:,3])>1.5)]


def aggregate(v,meta):
    v=v[:,:,cols];out=np.empty((len(v),4,192),'f')
    for i,r in enumerate(reset_flags(meta)):
        state=np.repeat(v[i,None],4,axis=0) if r else rates*state+(1-rates)*v[i]
        out[i]=state.reshape(4,192)
    return out


def smooth(p,meta,alpha=.9):
    out=[]; prior=np.ones(12)/12
    for reset,q in zip(reset_flags(meta),p):
        if reset:prior=np.ones(12)/12
        prior=q*(alpha*prior+(1-alpha)/12);prior/=max(prior.sum(),1e-30);out.append(prior.copy())
    return np.asarray(out)


def metrics(p,key,filtered=True):
    pred=(smooth(p,ids[key]) if filtered else p).argmax(1); y=ys[key]
    person={str(int(s)):float(accuracy_score(y[ids[key][:,0]==s],pred[ids[key][:,0]==s])) for s in np.unique(ids[key][:,0])}
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=np.arange(12),average='macro',zero_division=0)),worst_person=min(person.values()),per_person=person)


def fit_gaussian(x,y,nproto=3):
    # Quantized input/centres, int16 readout; exponential is float here.
    sc=max(float(np.max(np.abs(x)))/127,1e-7)
    q=lambda z:np.clip(np.rint(z/sc),-127,127).astype(np.int8)
    centers=np.concatenate([KMeans(n_clusters=nproto,n_init=3,random_state=17).fit(x[y==j]).cluster_centers_ for j in range(12)])
    cq=q(centers)
    d=cdist(q(x),cq,'sqeuclidean'); bw=max(float(np.median(d)),1e-7)
    head=Ridge(alpha=.1).fit(np.exp(-d/bw),np.eye(12)[y]); ws=max(float(np.max(abs(head.coef_)))/32767,1e-10)
    return dict(centers=cq,weights=np.rint(head.coef_.T/ws).astype(np.int16),bias=head.intercept_.astype(np.float32),scale=sc,ws=ws,bw=bw)


def gauss_predict(g,x):
    q=np.clip(np.rint(x/g['scale']),-127,127).astype(np.int8)
    logits=np.exp(-cdist(q,g['centers'],'sqeuclidean')/g['bw'])@(g['weights']*g['ws'])+g['bias']
    logits=np.clip(np.rint(logits*128),-128,127)
    return softmax(logits/16,axis=1),np.diff(np.sort(logits,axis=1)[:,-2:],axis=1).ravel()


def selected_raw(x,columns):
    columns=np.asarray(columns); n=len(x); sites=x[:,:,1:].reshape(n,WIDTH,3,13)
    out=np.empty((n,3,len(columns)),np.float32)
    wavecols=columns[columns<135]; needg=np.any(wavecols%9>=3) or np.any((columns>=135)&(columns<141))
    acc=sites[:,:,:,1:4]
    if needg:
        g=acc.mean(1); g=g/(np.linalg.norm(g,axis=-1,keepdims=True)+1e-7)
    if len(wavecols):
        # Only derived channels used by the selected descriptors.
        waves={}
        for j in np.unique(wavecols%9):
            sensor=j%3; a=sites[:,:,:, [1,7,10][sensor]:[4,10,13][sensor]]
            if j<3: wv=np.linalg.norm(a,axis=-1)
            elif j<6: wv=(a*g[:,None]).sum(-1)
            else:
                v=(a*g[:,None]).sum(-1); length=np.linalg.norm(a,axis=-1); wv=np.sqrt(np.maximum(length**2-v**2,0))
            waves[j]=wv
        cache={}
    for i,col in enumerate(columns):
        if col<135:
            op,j=divmod(int(col),9); wv=waves[j]
            if j not in cache: cache[j]={}
            c=cache[j]
            if op==0: v=wv.mean(1)
            elif op==2: v=abs(np.diff(wv,axis=1)).mean(1)
            elif op in (3,4,5): v=np.quantile(wv,[.1,.5,.9][op-3],axis=1)
            else:
                if 'center' not in c:
                    c['center']=wv-wv.mean(1,keepdims=True); c['var']=(c['center']**2).mean(1)+1e-7
                w=c['center']; var=c['var']
                if op==1:v=np.sqrt(var)
                elif op==6:v=np.clip((w**3).mean(1)/var**1.5,-8,8)
                elif op<11:
                    lag=[8,20,40,64][op-7];v=(w[:,lag:]*w[:,:-lag]).mean(1)/var
                else:
                    if 'power' not in c:c['power']=np.abs(np.fft.rfft(w,axis=1))**2/WIDTH**2
                    a,b=[(1,4),(4,8),(8,16),(16,26)][op-11];v=c['power'][:,a:b].sum(1)
        elif col<138:v=g[:,:,col-135]
        elif col<141:v=np.abs(g[:,:,col-138])
        elif col==141:v=np.broadcast_to(x[:,:,0].mean(1)[:,None],(n,3))
        else:v=sites[:,:,:,0].mean(1)
        out[:,:,i]=np.sign(v)*np.log1p(abs(v))
    return np.clip((out-fm[:,columns])/fs[:,columns],-6,6).astype(np.float32)


def build_next(config):

    width = config["width"]
    kind = config["kind"]
    dropout = config["dropout"]

    inp = keras.Input(shape=(4, 192))
    x = inp

    if kind == "gru":

        x = L.Dense(
            width,
            activation="relu"
        )(x)

        x = L.GRU(
            width,
            unroll=True,
            reset_after=True
        )(x)

    elif kind == "projected_gru":

        # Compress features before recurrent inference.
        projection = max(16, width // 2)

        x = L.Dense(
            projection,
            activation="relu"
        )(x)

        x = L.GRU(
            width,
            unroll=True,
            reset_after=True
        )(x)

    elif kind in ["res", "tcn"]:

        x = L.Reshape((1, 4, 192))(x)
        x = next_conv(x, width, 1)

        dilations = [1, 2] if kind == "tcn" else [1, 1]

        for dilation in dilations:
            x = residual_block(x, width, dilation)

        # Preserve distinctions between EMA scales.
        # Avoid averaging them into a single descriptor.
        x = L.Flatten()(x)

    elif kind == "hybrid":

        x = L.Reshape((1, 4, 192))(x)
        x = next_conv(x, width, 1)

        x = residual_block(x, width, 1)
        x = residual_block(x, width, 2)

        x = L.Reshape((4, width))(x)

        x = L.GRU(
            width,
            unroll=True,
            reset_after=True
        )(x)

    elif kind == "mlp":

        # Compact learned classifier for comparison.
        # Shared projection across all four temporal scales.
        x = L.Dense(
            max(16, width // 2),
            activation="relu"
        )(x)

        x = L.Flatten()(x)

        x = L.Dense(
            width,
            activation="relu"
        )(x)

    else:
        raise ValueError(kind)

    x = L.Dropout(dropout)(x)

    x = L.Dense(
        width,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(1e-5)
    )(x)

    x = L.Dropout(dropout / 2)(x)

    outputs = L.Dense(12)(x)

    return keras.Model(
        inp,
        outputs,
        name=config["name"]
    )


def next_conv(x, width, kernel=3, dilation=1,
              activation=True):

    x = L.Conv2D(
        width,
        (1, kernel),
        padding="same",
        dilation_rate=(1, dilation),
        use_bias=False
    )(x)

    x = L.BatchNormalization()(x)

    if activation:
        x = L.ReLU()(x)

    return x


def residual_block(x, width, dilation=1):

    shortcut = x

    x = next_conv(x, width, 3, dilation)
    x = next_conv(x, width, 1, activation=False)

    x = L.Add()([shortcut, x])
    return L.ReLU()(x)


def build_teacher():

    inp = keras.Input(shape=(4, 192))

    x = L.Dense(128, activation="relu")(inp)
    x = L.BatchNormalization()(x)

    x = L.Flatten()(x)

    x = L.Dense(256, activation="relu")(x)
    x = L.BatchNormalization()(x)
    x = L.Dropout(0.35)(x)

    shortcut = L.Dense(128)(x)

    x = L.Dense(128, activation="relu")(x)
    x = L.BatchNormalization()(x)
    x = L.Dropout(0.25)(x)

    x = L.Dense(128)(x)
    x = L.Add()([shortcut, x])
    x = L.ReLU()(x)

    x = L.Dense(64, activation="relu")(x)
    outputs = L.Dense(12)(x)

    return keras.Model(inp, outputs)


def c_augment(x):
    shape=tf.stack([tf.shape(x)[0],1,tf.shape(x)[2]])
    gain=tf.random.uniform(shape,.90,1.10)
    mask=tf.cast(tf.random.uniform(shape)>.06,tf.float32)
    return (x*gain+tf.random.normal(tf.shape(x),stddev=.035)+tf.random.normal(shape,stddev=.025))*mask


def c_classification_loss(y, logits):

    y = tf.cast(
        tf.reshape(y, [-1]),
        tf.int32
    )

    targets = tf.one_hot(y, 12)

    targets = (
        targets * 0.97 + 0.03 / 12.0
    )

    return tf.nn.softmax_cross_entropy_with_logits(
        labels=targets,
        logits=logits
    )


def supervised_contrastive(
    embedding,
    labels,
    subjects,
    temperature=0.10
):

    embedding = tf.math.l2_normalize(
        embedding,
        axis=1
    )

    labels = tf.reshape(labels, [-1])
    subjects = tf.reshape(subjects, [-1])

    similarity = tf.matmul(
        embedding,
        embedding,
        transpose_b=True
    ) / temperature

    n = tf.shape(similarity)[0]

    nonself = 1.0 - tf.eye(
        n,
        dtype=tf.float32
    )

    same_class = tf.cast(
        labels[:, None] == labels[None, :],
        tf.float32
    )

    different_subject = tf.cast(
        subjects[:, None] != subjects[None, :],
        tf.float32
    )

    # Prefer cross-subject positive pairs.
    positives = (
        same_class *
        nonself *
        (1.0 + different_subject)
    )

    masked_similarity = (
        similarity -
        1e9 * (1.0 - nonself)
    )

    log_prob = (
        masked_similarity -
        tf.reduce_logsumexp(
            masked_similarity,
            axis=1,
            keepdims=True
        )
    )

    positive_count = tf.reduce_sum(
        positives,
        axis=1
    )

    loss = -tf.math.divide_no_nan(
        tf.reduce_sum(
            positives * log_prob,
            axis=1
        ),
        positive_count
    )

    valid = tf.cast(
        positive_count > 0,
        tf.float32
    )

    return tf.math.divide_no_nan(
        tf.reduce_sum(loss * valid),
        tf.reduce_sum(valid)
    )


def distillation_loss(
    teacher_logits,
    student_logits,
    temperature=3.0
):

    teacher_prob = tf.nn.softmax(
        teacher_logits / temperature,
        axis=-1
    )

    student_log_prob = tf.nn.log_softmax(
        student_logits / temperature,
        axis=-1
    )

    teacher_log_prob = tf.nn.log_softmax(
        teacher_logits / temperature,
        axis=-1
    )

    kl = tf.reduce_sum(
        teacher_prob *
        (teacher_log_prob - student_log_prob),
        axis=-1
    )

    return tf.reduce_mean(kl) * temperature**2


def convert(model,x,path):
    rng=np.random.default_rng(123); idx=rng.choice(len(x),min(400,len(x)),replace=False)
    def rep():
        for i in idx:yield [x[i:i+1].astype('f')]
    cv=tf.lite.TFLiteConverter.from_keras_model(model);cv.optimizations=[tf.lite.Optimize.DEFAULT];cv.representative_dataset=rep
    cv.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8];cv.inference_input_type=tf.int8;cv.inference_output_type=tf.int8
    blob=cv.convert();path.write_bytes(blob);return len(blob)


def int8_predict(path,x):
    it=tf.lite.Interpreter(model_path=str(path),num_threads=1);it.allocate_tensors();a=it.get_input_details()[0];b=it.get_output_details()[0]
    assert a['dtype']==np.int8 and b['dtype']==np.int8
    si,zi=a['quantization'];so,zo=b['quantization'];assert si>0 and so>0
    out=[]; start=time.perf_counter()
    for v in x:
        it.set_tensor(a['index'],np.clip(np.rint(v[None]/si+zi),-128,127).astype('int8'));it.invoke();out.append((it.get_tensor(b['index'])[0].astype('f')-zo)*so)
    ops=sorted(set(o['op_name'] for o in it._get_ops_details() if o['op_name']!='DELEGATE'))
    return softmax(np.stack(out),axis=1),dict(host_us_per_window=(time.perf_counter()-start)*1e6/len(x),ops=ops)


def estimates(model):
    mac=0; largest=0
    for l in model.layers:
        try:
            sh=tuple(l.output.shape)[1:]; n=int(np.prod(sh));largest=max(largest,n)
            if isinstance(l,L.Conv2D):mac+=n*np.prod(l.kernel_size)*int(l.input.shape[-1])//l.groups
            elif isinstance(l,L.DepthwiseConv2D):mac+=n*np.prod(l.kernel_size)
            elif isinstance(l,L.Dense):mac+=n*int(l.input.shape[-1])
            elif isinstance(l,L.GRU):mac+=int(l.input.shape[1])*3*l.units*(int(l.input.shape[-1])+l.units)
        except (TypeError,ValueError,AttributeError):pass
    return dict(parameters=model.count_params(),estimated_macs=int(mac),largest_int8_tensor_bytes=largest)
